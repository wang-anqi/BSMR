from envs import REGISTRY as env_REGISTRY
from functools import partial
from components.episode_buffer import EpisodeBatch
from multiprocessing import Pipe, Process, set_start_method
import numpy as np
import torch as th
import inspect
import time

# Based (very) heavily on SubprocVecEnv from OpenAI Baselines
# https://github.com/openai/baselines/blob/master/baselines/common/vec_env/subproc_vec_env.py
class ParallelRunner:

    def __init__(self, args, logger,json_logger=None,txt_logger=None):
        self.args = args
        self.logger = logger
        self.json_logger = json_logger 
        self.txt_logger = txt_logger 
        self.batch_size = self.args.batch_size_run          # parallel envs

        # Make subprocesses for the envs
        self.parent_conns, self.worker_conns = zip(*[Pipe() for _ in range(self.batch_size)])
        env_fn = env_REGISTRY[self.args.env]
        env_args = [self.args.env_args.copy() for _ in range(self.batch_size)]
        for i in range(self.batch_size):
            env_args[i]["seed"] += i

        self.ps = [Process(target=env_worker, args=(worker_conn, CloudpickleWrapper(partial(env_fn, **env_arg))))
                            for env_arg, worker_conn in zip(env_args, self.worker_conns)]

        for p in self.ps:
            p.daemon = True
            p.start()

        self.parent_conns[0].send(("get_env_info", None))
        self.env_info = self.parent_conns[0].recv()
        self.episode_limit = self.env_info["episode_limit"]

        self.t = 0

        self.t_env = 0

        self.train_returns = []
        self.test_returns = []
        self.train_stats = {}
        self.test_stats = {}

        self.log_train_stats_t = -100000

        # --- EIR-MAPPO: Adversary attributes ---
        self.total_episodes_run = 0
        # self.adapt_adv_probs will be initialized in setup, once n_agents is known
        self.adapt_adv_probs = None

    def setup(self, scheme, groups, preprocess, mac):
        # Add adversary-related fields to the scheme
        scheme.update({
            "adv_actions": scheme["actions"].copy(),
            "belief": {
                "vshape": (self.args.n_agents,),
                "group": "agents",
                "dtype": th.float32,
            },
            # adversary_id is an episode-level property
            "adversary_id": {
                "vshape": (1,),
                "dtype": th.long,
                "episode_const": True,
            },
        })

        self.new_batch = partial(EpisodeBatch, scheme, groups, self.batch_size, self.episode_limit + 1,
                                 preprocess=preprocess, device=self.args.device)
        self.mac = mac
        self.scheme = scheme
        self.groups = groups
        self.preprocess = preprocess

        # --- EIR-MAPPO: Initialize adversary attributes that need n_agents ---
        if getattr(self.args, "random_adversary", False):
            self.adapt_adv_probs = np.zeros(self.args.n_agents)

    def _softmax(self, x, axis=None):
        x = x - np.max(x, axis=axis, keepdims=True)
        y = np.exp(x)
        return y / np.sum(y, axis=axis, keepdims=True)

    def get_env_info(self):
        return self.env_info

    def save_replay(self):
        pass

    def close_env(self):
        for parent_conn in self.parent_conns:
            parent_conn.send(("close", None))

    def reset(self):
        self.batch = self.new_batch()

        # Reset the envs
        for parent_conn in self.parent_conns:
            parent_conn.send(("reset", None))

        pre_transition_data = {
            "state": [],
            "avail_actions": [],
            "obs": []
        }

        # Get the obs, state and avail_actions back
        for parent_conn in self.parent_conns:
            data = parent_conn.recv()
            pre_transition_data["state"].append(data["state"])
            pre_transition_data["avail_actions"].append(data["avail_actions"])
            pre_transition_data["obs"].append(data["obs"])
        
        ## pre_transition_data["state"]: len = 10 etc
        self.batch.update(pre_transition_data, ts=0)

        # Reset env time variables
        self.t = 0
        self.env_steps_this_run = 0

        self.batch.update({"adversary_id": self.agent_adversary_ids}, ts=0)

        return

    def run(self, test_mode=False):
        # -- Decide adversary for each parallel episode ---
        agent_adversary_ids = [-1] * self.batch_size
        is_adversary_episodes = [False] * self.batch_size
        
        # if getattr(self.args, "random_adversary", False) and not test_mode:
        #     for i in range(self.batch_size):
        #         episode_idx = self.total_episodes_run + i
        #         victim_interval = getattr(self.args, "victim_interval", 1)
                
        #         should_be_adversary = False
        #         if episode_idx % victim_interval == 0:
        #             if np.random.rand() < getattr(self.args, "adv_prob", 0.5):
        #                 should_be_adversary = True
        #         else:
        #             should_be_adversary = True # This seems to be the logic from episode_runner

        #         if should_be_adversary:
        #             is_adversary_episodes[i] = True
        #             if getattr(self.args, "adapt_adversary", False):
        #                 probs = self._softmax(-1 * self.adapt_adv_probs)
        #                 agent_adversary_ids[i] = np.random.choice(self.args.n_agents, p=probs)
        #             else:
        #                 agent_adversary_ids[i] = np.random.choice(self.args.n_agents)
        
        # === 对抗注入决策（支持训练/测试独立控制） ===
        # 训练时：使用 adv_prob + victim_interval + adapt_adversary（原有逻辑）
        # 测试时：使用 test_adv_prob，简化为纯伯努利采样 + 均匀选人
        
        if test_mode:
            current_adv_prob = getattr(self.args, "test_adv_prob", 0.0)
            should_inject = getattr(self.args, "random_adversary", False) and current_adv_prob > 0
        else:
            current_adv_prob = getattr(self.args, "adv_prob", 0.5)
            should_inject = getattr(self.args, "random_adversary", False)

        if should_inject:
            for i in range(self.batch_size):
                episode_idx = self.total_episodes_run + i
                victim_interval = getattr(self.args, "victim_interval", 1)
                
                should_be_adversary = False
                if test_mode:
                    # 测试时：直接按 test_adv_prob 概率注入，不使用 victim_interval
                    if np.random.rand() < current_adv_prob:
                        should_be_adversary = True
                else:
                    # 训练时：保持原有的 victim_interval 逻辑
                    if episode_idx % victim_interval == 0:
                        if np.random.rand() < current_adv_prob:
                            should_be_adversary = True
                    else:
                        should_be_adversary = True

                if should_be_adversary:
                    is_adversary_episodes[i] = True
                    if getattr(self.args, "adapt_adversary", False) and not test_mode:
                        # 训练时：自适应选择对抗者（选历史表现最差的 agent）
                        probs = self._softmax(-1 * self.adapt_adv_probs)
                        agent_adversary_ids[i] = np.random.choice(self.args.n_agents, p=probs)
                    else:
                        # 测试时 或 不自适应：均匀随机选择对抗者
                        agent_adversary_ids[i] = np.random.choice(self.args.n_agents)
        
        # Store for use in reset()
        self.agent_adversary_ids = [(adv_id,) for adv_id in agent_adversary_ids]

        # Reset envs to run new parallel episodes
        self.reset()

        all_terminated = False
        episode_returns = [0 for _ in range(self.batch_size)]
        episode_lengths = [0 for _ in range(self.batch_size)]
        self.mac.init_hidden(batch_size=self.batch_size)       
        terminated = [False for _ in range(self.batch_size)]
        envs_not_terminated = [b_idx for b_idx, termed in enumerate(terminated) if not termed]  # list of the indexes of the unterminated envs
        final_env_infos = []  # may store extra stats like battle won. this is filled in ORDER OF TERMINATION

        belief_correct_log = []
        adv_episode_count_log = []
        all_rewards = [[] for _ in range(self.batch_size)]
        all_beliefs = [[] for _ in range(self.batch_size)]


        while True:
            
            # Create a batch of data for the environments that are not terminated
            unterminated_batch = self.batch[envs_not_terminated]

            # Get the adversary info for the unterminated environments
            is_adv_list = [is_adversary_episodes[b_idx] for b_idx in envs_not_terminated]
            adv_id_list = [agent_adversary_ids[b_idx] for b_idx in envs_not_terminated]
            
            # Batched action selection
            actions, adv_actions, beliefs = self.mac.select_actions(unterminated_batch, t_ep=self.t, t_env=self.t_env,
                                                                   test_mode=test_mode,
                                                                   is_adversary_episode=is_adv_list,
                                                                   agent_adversary_id=adv_id_list,
                                                                   mac_indices=envs_not_terminated) # Pass the indices for hidden state slicing

            if self.t == 0 and not test_mode:
                belief_correct = 0
                adv_episode_count = 0
                for i, b_idx in enumerate(envs_not_terminated):
                    if is_adversary_episodes[b_idx]:
                        adv_episode_count += 1
                        predicted_adv = th.argmax(beliefs[i])
                        if predicted_adv == agent_adversary_ids[b_idx]:
                            belief_correct += 1
                if adv_episode_count > 0:
                    belief_correct_log.append(belief_correct)
                    adv_episode_count_log.append(adv_episode_count)

            # ---  Create input_actions by substituting adversary actions ---
            input_actions = actions.clone()
            for i, b_idx in enumerate(envs_not_terminated):
                if is_adversary_episodes[b_idx]:
                    # The i-th action in the batch corresponds to the b_idx-th environment
                    adv_agent_id = agent_adversary_ids[b_idx]
                    input_actions[i, adv_agent_id] = adv_actions[i, adv_agent_id]
            
            # 收集每个环境的信念数据（用于消融实验日志）
            for i, b_idx in enumerate(envs_not_terminated):
                # beliefs shape: [len(envs_not_terminated), n_agents, n_agents]
                # 取每个智能体对其他智能体的信念概率（softmax后）
                belief_snapshot = th.softmax(beliefs[i], dim=-1).detach().cpu().tolist()
                all_beliefs[b_idx].append(belief_snapshot)

            
            cpu_input_actions = input_actions.to("cpu").numpy()

            # Update the actions taken
            actions_chosen = {
                # 存储实际执行到环境里的动作（已包含被对抗者覆盖后的动作）
                "actions": input_actions.unsqueeze(1),
                "adv_actions": adv_actions.unsqueeze(1),
                "belief": beliefs.unsqueeze(1)
            }
            self.batch.update(actions_chosen, bs=envs_not_terminated, ts=self.t, mark_filled=False)

            # Send actions to each env
            action_idx = 0
            for idx, parent_conn in enumerate(self.parent_conns):
                if idx in envs_not_terminated: # We produced actions for this env
                    if not terminated[idx]: # Only send the actions to the env if it hasn't terminated
                        parent_conn.send(("step", cpu_input_actions[action_idx]))
                    action_idx += 1 # actions is not a list over every env

            # Update envs_not_terminated
            envs_not_terminated = [b_idx for b_idx, termed in enumerate(terminated) if not termed]
            all_terminated = all(terminated)
            if all_terminated:
                break

            # Post step data we will insert for the current timestep
            post_transition_data = {
                "reward": [],
                "terminated": []
            }
            # Data for the next step we will insert in order to select an action
            pre_transition_data = {
                "state": [],
                "avail_actions": [],
                "obs": []
            }

            # Receive data from each unterminated parallel env
            for idx, parent_conn in enumerate(self.parent_conns):
                if not terminated[idx]:
                    # Receive data from this parallel env
                    data = parent_conn.recv()       ## data["avail_actions"]: list of len(num_agents) of tensors (one-hot), same for the other keys
                    
                    # Get Team Reward
                    post_transition_data["reward"].append((data["reward"],))
                    episode_returns[idx] += data["reward"]
                    # debug用的
                
                    all_rewards[idx].append(data["reward"])
                   
                    episode_lengths[idx] += 1

                    if not test_mode:
                        self.env_steps_this_run += 1            # calculates all steps from all parallel runs

                    # Get terminated flag
                    env_terminated = False
                    if data["terminated"]:
                        final_env_infos.append(data["info"])
                    if data["terminated"] and not data["info"].get("episode_limit", False):
                        env_terminated = True
                    terminated[idx] = data["terminated"]
                    post_transition_data["terminated"].append((env_terminated,))

                    # Data for the next timestep needed to select an action
                    pre_transition_data["state"].append(data["state"])
                    pre_transition_data["avail_actions"].append(data["avail_actions"])
                    pre_transition_data["obs"].append(data["obs"])

            # Add post_transiton data into the batch
            self.batch.update(post_transition_data, bs=envs_not_terminated, ts=self.t, mark_filled=False)

            # Move onto the next timestep
            self.t += 1

            # Add the pre-transition data for the next timestep
            self.batch.update(pre_transition_data, bs=envs_not_terminated, ts=self.t, mark_filled=True)

        if not test_mode:
            self.t_env += self.env_steps_this_run
            self.total_episodes_run += self.batch_size

        # Get stats back for each parallel env
        for parent_conn in self.parent_conns:
            parent_conn.send(("get_stats",None))
        env_stats = []
        for parent_conn in self.parent_conns:
            env_stat = parent_conn.recv()
            env_stats.append(env_stat)

        # Calculate stats
        cur_stats = self.test_stats if test_mode else self.train_stats
        cur_returns = self.test_returns if test_mode else self.train_returns
        log_prefix = "test_" if test_mode else ""
        infos = [cur_stats] + final_env_infos
        cur_stats.update({k: sum(d.get(k, 0) for d in infos) for k in set.union(*[set(d) for d in infos])})
        cur_stats["n_episodes"] = self.batch_size + cur_stats.get("n_episodes", 0)
        cur_stats["ep_length"] = sum(episode_lengths) + cur_stats.get("ep_length", 0)

        if not test_mode:
            if sum(adv_episode_count_log) > 0:
                cur_stats["belief_accuracy"] = sum(belief_correct_log) / sum(adv_episode_count_log)
            else:
                cur_stats["belief_accuracy"] = 0
            cur_stats["n_adv_episodes"] = sum(adv_episode_count_log)


        # === 消融实验日志：记录每回合的信念值和真实对抗者类型 ===
        # 设定一个稳定步数阈值，例如 100 万步（建议写在配置文件中，这里提供 getattr 安全获取方式）
        stable_step_threshold = getattr(self.args, "belief_log_step_threshold", 1500000) 
        num_log_points = 10  # 期望记录的采样点数量
        
        
        # 增加条件：只有达到稳定步数后才进行记录
        # === 消融实验日志：记录每回合的信念值和真实对抗者类型 ===
        if not test_mode and self.json_logger is not None and self.t_env >= stable_step_threshold:
            for b_idx in range(self.batch_size):
                ep_len = len(all_beliefs[b_idx])
                sampled_beliefs = []
                
                if ep_len > 0:
                    # 均匀采样 10 个索引点；如果实际回合长度不到 10，则取实际所有点
                    if ep_len >= num_log_points:
                        # 使用 linspace 确保包含首尾，并在中间均匀分布
                        indices = np.linspace(0, ep_len - 1, num_log_points, dtype=int)
                    else:
                        indices = np.arange(ep_len)
                        
                    sampled_beliefs = [all_beliefs[b_idx][idx] for idx in indices]

                episode_belief_record = {
                    "episode_id": self.total_episodes_run - self.batch_size + b_idx,
                    "t_env": self.t_env,
                    "adversary_id": agent_adversary_ids[b_idx],
                    "is_adversary_episode": is_adversary_episodes[b_idx],
                    "episode_return": episode_returns[b_idx],
                    "episode_length": episode_lengths[b_idx],
                    # 将均匀采样的 10 个信念值直接作为列表存入，不再使用 t0/t_mid/t_final 散装字段
                    "sampled_beliefs": sampled_beliefs 
                }
                self.json_logger.log_stat("ablation_belief_trace", episode_belief_record, self.t_env)


        cur_returns.extend(episode_returns)

        n_test_runs = max(1, self.args.test_nepisode // self.batch_size) * self.batch_size
        if test_mode and (len(self.test_returns) == n_test_runs):
            self._log(cur_returns, cur_stats, log_prefix)
        elif self.t_env - self.log_train_stats_t >= self.args.runner_log_interval:
            self._log(cur_returns, cur_stats, log_prefix)
            if hasattr(self.mac.action_selector, "epsilon"):
                self.logger.log_stat("epsilon", self.mac.action_selector.epsilon, self.t_env)

            self.log_train_stats_t = self.t_env

        return self.batch

    def _log(self, returns, stats, prefix):
        self.logger.log_stat(prefix + "return_mean", np.mean(returns), self.t_env)
        self.logger.log_stat(prefix + "return_std", np.std(returns), self.t_env)
        
        if self.txt_logger is not None and prefix == "test_" :
              self.txt_logger.log(self.t_env, np.mean(returns))
        
        if self.json_logger is not None:
            self.json_logger.log_stat(prefix + "return_target_mean", np.mean(returns), self.t_env)
            self.json_logger.log_stat(prefix + "return_target_std", np.std(returns), self.t_env)
            
       
       
        returns.clear()

        for k, v in stats.items():
            if k != "n_episodes":
                self.logger.log_stat(prefix + k + "_mean" , v/stats["n_episodes"], self.t_env)
        stats.clear()


def env_worker(remote, env_fn):
    # Make environment
    env = env_fn.x() 
    # episode_limit = 50
    # cur_steps = 0  # 
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            actions = data
            reward, terminated, env_info = env.step(actions)
            
            # maddpg强制结束
            # cur_steps += 1
            # if cur_steps >= episode_limit:
            #     terminated = True  # 强制结束
                
            # Return the observations, avail_actions and state to make the next action
            state = env.get_state()
            avail_actions = env.get_avail_actions()
            obs = env.get_obs()
            
            # print(state)
            # print(obs)
            # env_rendered = env.render()            
            # time.sleep(5)
         
                
            
            remote.send({
                # Data for the next timestep needed to pick an action
                "state": state,
                "avail_actions": avail_actions,
                "obs": obs,
                # Rest of the data for the current timestep
                "reward": reward,
                "terminated": terminated,
                "info": env_info
            })
        elif cmd == "reset":
            env.reset()
            remote.send({
                "state": env.get_state(),
                "avail_actions": env.get_avail_actions(),
                "obs": env.get_obs()
            })
        elif cmd == "close":
            env.close()
            remote.close()
            break
        elif cmd == "get_env_info":
            remote.send(env.get_env_info())
        elif cmd == "get_stats":
            remote.send(env.get_stats())
        else:
            raise NotImplementedError


class CloudpickleWrapper():
    """
    Uses cloudpickle to serialize contents (otherwise multiprocessing tries to use pickle)
    """
    def __init__(self, x):
        self.x = x
    def __getstate__(self):
        import cloudpickle
        return cloudpickle.dumps(self.x)
    def __setstate__(self, ob):
        import pickle
        self.x = pickle.loads(ob)

