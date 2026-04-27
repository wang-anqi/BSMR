"""
Fixed MADDPG Learner

Changes from original:
    1. FIXED double-softmax bug: forward() now returns raw logits,
       softmax is applied exactly once in _build_policy_actions().
    2. ADDED adversary training: the adversary agent is trained to
       minimize team reward (maximize damage), matching SABER's setup.
    3. Compatible with MADDPGMAC which returns raw logits from forward().
    4. [FIX] _soft_update_targets: 同步更新 target_mac 的 adv_agent 参数。
    5. [FIX] _build_adv_policy_actions: 对抗训练与执行逻辑对齐——
       只替换 batch["adversary_id"] 指定的那一个智能体的动作，
       其余位置保持防御者策略输出，与 parallel_runner 的执行行为完全一致。
"""

import copy
from typing import Optional

import torch as th
from torch import nn
from torch.optim import Adam

from components.episode_buffer import EpisodeBatch
from modules.critics import REGISTRY as critic_registry


class MADDPGLearner:
    """MADDPG learner with adversary co-training for fair baseline comparison.

    Architecture:
        - Defender: centralized critic Q(s, u_all) + decentralized actor π(o_i)
        - Adversary: separate actor π_adv(o_i) trained with -reward
        - Both share the same critic architecture but adversary uses negated TD targets
    """

    def __init__(self, mac, scheme, logger, args, json_logger=None,
                 mle_learner: Optional[object] = None):
        self.args = args
        self.mac = mac
        self.logger = logger
        self.json_logger = json_logger
        self.scheme = scheme
        self.n_agents = args.n_agents
        self.n_actions = args.n_actions

        # ---- Defender optimizer ----
        self.agent_params = list(mac.parameters())
        self.agent_optimiser = Adam(
            self.agent_params, lr=getattr(args, "lr_actor", args.lr)
        )

        # ---- Adversary optimizer ----
        self.adv_params = list(mac.adv_parameters())
        self.adv_optimiser = Adam(
            self.adv_params, lr=getattr(args, "lr_actor", args.lr)
        )

        # ---- Centralized critic (shared for defender) ----
        critic_cls = critic_registry[args.critic_type]
        self.critic = critic_cls(scheme, args)
        self.target_critic = copy.deepcopy(self.critic)

        self.critic_params = list(self.critic.parameters())
        self.critic_optimiser = Adam(
            self.critic_params, lr=getattr(args, "lr_critic", args.lr)
        )

        # ---- Target MAC for stable target actions ----
        self.target_mac = copy.deepcopy(self.mac)

        self.last_target_update_step = 0
        self.train_steps = 0
        self.log_stats_t = -self.args.learner_log_interval - 1

        self.mle_learner = mle_learner

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int,
              new_rewards=None):
        """Single training step on a batch of full episodes."""
        _ = new_rewards  # not used by MADDPG baseline

        # ---- Extract masks ----
        rewards = batch["reward"][:, :-1]                    # (bs, T, 1)
        terminated = batch["terminated"][:, :-1].float()     # (bs, T, 1)
        mask = batch["filled"][:, :-1].float()               # (bs, T, 1)
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])

        if mask.sum().item() == 0:
            self.logger.log_stat("maddpg_mask_zero", 1, t_env)
            return

        # ---- Build critic inputs ----
        critic_inputs, actions, critic_inputs_next, next_actions = \
            self._build_critic_inputs(batch)

        # Broadcast to agent dimension
        rewards_agents = rewards.expand(-1, -1, self.n_agents)
        terminated_agents = terminated.expand(-1, -1, self.n_agents)
        mask_agents = mask.expand(-1, -1, self.n_agents)

        # ==============================================================
        #  1. Critic update (standard MADDPG)
        # ==============================================================
        q_vals = self.critic(critic_inputs, actions)[:, :-1]
        target_q_vals = self.target_critic(
            critic_inputs_next, next_actions
        )[:, :-1].detach()

        targets = rewards_agents + self.args.gamma * (1 - terminated_agents) * target_q_vals
        td_error = q_vals - targets
        masked_td_error = td_error * mask_agents
        critic_loss = (masked_td_error ** 2).sum() / mask_agents.sum()

        self.critic_optimiser.zero_grad()
        critic_loss.backward()
        critic_grad_norm = nn.utils.clip_grad_norm_(
            self.critic_params, self.args.grad_norm_clip
        )
        self.critic_optimiser.step()

        # ==============================================================
        #  2. Defender actor update: maximize Q
        # ==============================================================
        self.agent_optimiser.zero_grad()
        policy_actions = self._build_policy_actions(batch)
        q_policy = self.critic(critic_inputs, policy_actions)[:, :-1]

        actor_loss = -(q_policy * mask_agents).sum() / mask_agents.sum()
        actor_loss.backward()
        actor_grad_norm = nn.utils.clip_grad_norm_(
            self.agent_params, self.args.grad_norm_clip
        )
        self.agent_optimiser.step()

        # ==============================================================
        #  3. Adversary actor update: minimize Q (maximize damage)
        #     对抗动作只替换 adversary_id 位置，其余位置用防御者策略，
        #     与 parallel_runner 的执行逻辑完全一致。
        # ==============================================================
        self.adv_optimiser.zero_grad()
        adv_policy_actions = self._build_adv_policy_actions(batch)
        q_adv_policy = self.critic(critic_inputs, adv_policy_actions)[:, :-1]

        # Adversary wants to MINIMIZE team reward → maximize negative Q
        adv_loss = (q_adv_policy * mask_agents).sum() / mask_agents.sum()
        adv_loss.backward()
        adv_grad_norm = nn.utils.clip_grad_norm_(
            self.adv_params, self.args.grad_norm_clip
        )
        self.adv_optimiser.step()

        # ==============================================================
        #  4. Target network soft/hard update
        # ==============================================================
        self.train_steps += 1
        self._update_targets()

        # ---- Logging ----
        if t_env - self.log_stats_t >= self.args.learner_log_interval:
            self.logger.log_stat("maddpg_critic_loss", critic_loss.item(), t_env)
            self.logger.log_stat("maddpg_actor_loss", actor_loss.item(), t_env)
            self.logger.log_stat("maddpg_adv_loss", adv_loss.item(), t_env)
            self.logger.log_stat("maddpg_critic_grad_norm",
                                 critic_grad_norm.item(), t_env)
            self.logger.log_stat("maddpg_actor_grad_norm",
                                 actor_grad_norm.item(), t_env)
            self.log_stats_t = t_env

    # ------------------------------------------------------------------
    #  Serialization
    # ------------------------------------------------------------------

    def cuda(self):
        self.mac.cuda()
        self.critic.cuda()
        self.target_critic.cuda()
        self.target_mac.cuda()

    def save_models(self, path: str):
        self.mac.save_models(path)
        th.save(self.critic.state_dict(), f"{path}/maddpg_critic.th")
        th.save(self.agent_optimiser.state_dict(), f"{path}/maddpg_actor_opt.th")
        th.save(self.adv_optimiser.state_dict(), f"{path}/maddpg_adv_opt.th")
        th.save(self.critic_optimiser.state_dict(), f"{path}/maddpg_critic_opt.th")

    def load_models(self, path: str):
        self.mac.load_models(path)
        self.critic.load_state_dict(
            th.load(f"{path}/maddpg_critic.th", map_location=lambda s, l: s)
        )
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.agent_optimiser.load_state_dict(
            th.load(f"{path}/maddpg_actor_opt.th", map_location=lambda s, l: s)
        )
        self.critic_optimiser.load_state_dict(
            th.load(f"{path}/maddpg_critic_opt.th", map_location=lambda s, l: s)
        )

    # ------------------------------------------------------------------
    #  Internal helpers
    # ------------------------------------------------------------------

    def _build_critic_inputs(self, batch: EpisodeBatch):
        """Build (s, u) and (s', u') inputs for centralized critics."""
        bs = batch.batch_size
        max_t = batch.max_seq_length

        states = batch["state"]
        obs = batch["obs"]
        actions_onehot = batch["actions_onehot"]

        # Next-step tensors
        states_next = th.cat([states[:, 1:], states[:, -1:]], dim=1)
        obs_next = th.cat([obs[:, 1:], obs[:, -1:]], dim=1)

        # Base: state replicated per agent
        base_inputs = states.unsqueeze(2).expand(-1, -1, self.n_agents, -1)
        base_inputs_next = states_next.unsqueeze(2).expand(-1, -1, self.n_agents, -1)

        if getattr(self.args, "obs_individual_obs", False):
            base_inputs = th.cat([base_inputs, obs], dim=-1)
            base_inputs_next = th.cat([base_inputs_next, obs_next], dim=-1)

        if getattr(self.args, "obs_last_action", False):
            zero_acs = th.zeros_like(actions_onehot[:, 0:1])
            last_acs = th.cat([zero_acs, actions_onehot[:, :-1]], dim=1)
            base_inputs = th.cat([base_inputs, last_acs], dim=-1)

            # ✅ next_inputs 的 last_action 应该是 t 时刻执行的动作（即 actions_onehot 本身）
            base_inputs_next = th.cat([base_inputs_next, actions_onehot], dim=-1)

        # Joint actions
        joint_actions = actions_onehot.view(bs, max_t, -1)
        joint_actions = joint_actions.unsqueeze(2).expand(-1, -1, self.n_agents, -1)

        # Target joint actions
        next_actions_joint = self._build_target_joint_actions(batch)
        next_actions_joint = next_actions_joint.unsqueeze(2).expand(
            -1, -1, self.n_agents, -1
        )

        return base_inputs, joint_actions, base_inputs_next, next_actions_joint

    def _build_target_joint_actions(self, batch: EpisodeBatch):
        """Target actions from target MAC (soft actions via softmax)."""
        bs = batch.batch_size
        max_t = batch.max_seq_length

        self.target_mac.init_hidden(bs)
        all_actions = []
        for t in range(max_t):
            # target_actions() returns soft (softmaxed) actions
            acts = self.target_mac.target_actions(batch, t)
            all_actions.append(acts.unsqueeze(1))
        all_actions = th.cat(all_actions, dim=1)
        return all_actions.view(bs, max_t, -1)

    def _build_policy_actions(self, batch: EpisodeBatch):
        """
        Build joint actions from current DEFENDER policy for actor update.

        FIXED: mac.forward() returns raw logits; softmax applied exactly ONCE here.
        """
        bs = batch.batch_size
        max_t = batch.max_seq_length

        self.mac.init_hidden(bs)
        all_actions = []
        for t in range(max_t):
            logits = self.mac.forward(batch, t)       # raw logits (bs, n_agents, n_actions)
            probs = th.softmax(logits, dim=-1)         # softmax applied ONCE
            all_actions.append(probs.unsqueeze(1))

        all_actions = th.cat(all_actions, dim=1)       # (bs, max_t, n_agents, n_actions)
        joint_actions = all_actions.view(bs, max_t, -1)
        joint_actions = joint_actions.unsqueeze(2).expand(-1, -1, self.n_agents, -1)
        return joint_actions

    def _build_adv_policy_actions(self, batch: EpisodeBatch):
        """
        [FIX] 对抗训练动作构造：与 parallel_runner 执行逻辑对齐。

        执行时（parallel_runner）：
            input_actions[b, adversary_id[b]] = adv_actions[b, adversary_id[b]]
            其余位置保持防御者输出。

        训练时（此函数）：
            对每个 batch 元素 b，读取 batch["adversary_id"][b] 确定受害者位置；
            joint_actions[b, :, adversary_id[b], :] = adv_probs
            其余位置 = defender_probs
            adversary_id == -1 表示该 episode 无对抗，整体使用防御者动作。
        """
        bs = batch.batch_size
        max_t = batch.max_seq_length

        # ------------------------------------------------------------------
        # Step 1：构造防御者动作  (bs, max_t, n_agents, n_actions)
        # ------------------------------------------------------------------
        self.mac.init_hidden(bs)
        defender_actions_list = []
        for t in range(max_t):
            logits = self.mac.forward(batch, t)          # (bs, n_agents, n_actions)
            probs = th.softmax(logits, dim=-1)
            defender_actions_list.append(probs.unsqueeze(1))
        # shape: (bs, max_t, n_agents, n_actions)
        defender_actions = th.cat(defender_actions_list, dim=1)

        # ------------------------------------------------------------------
        # Step 2：构造对抗者动作  (bs, max_t, n_agents, n_actions)
        # ------------------------------------------------------------------
        saved_adv_hidden = self.mac.adv_hidden_states
        if self.mac.args.agent == "rnn_ns":
            self.mac.adv_hidden_states = self.mac.adv_agent.init_hidden().repeat(
                bs * self.n_agents, 1
            )
        else:
            self.mac.adv_hidden_states = self.mac.adv_agent.init_hidden().unsqueeze(0).repeat(
                bs, self.n_agents, 1
            )

        adv_actions_list = []
        for t in range(max_t):
            agent_inputs = self.mac._build_inputs(batch, t)
            adv_h = self.mac.adv_hidden_states
            if adv_h is not None and adv_h.dim() == 3:
                adv_h = adv_h.reshape(-1, adv_h.shape[-1])

            adv_outs, new_adv_h = self.mac.adv_agent(agent_inputs, adv_h)

            if self.mac.args.agent == "rnn_ns":
                self.mac.adv_hidden_states = new_adv_h
            else:
                self.mac.adv_hidden_states = new_adv_h.view(bs, self.n_agents, -1)

            adv_outs_view = adv_outs.view(bs, self.n_agents, -1).clone()
            avail = batch["avail_actions"][:, t]
            if getattr(self.args, "mask_before_softmax", True):
                adv_outs_view[avail == 0] = -1e10
            probs = th.softmax(adv_outs_view, dim=-1)
            adv_actions_list.append(probs.unsqueeze(1))

        self.mac.adv_hidden_states = saved_adv_hidden
        # shape: (bs, max_t, n_agents, n_actions)
        adv_actions = th.cat(adv_actions_list, dim=1)

        # ------------------------------------------------------------------
        # Step 3：按 adversary_id 合并
        #
        # adversary_id: (bs, 1, 1) → 值为 [0, n_agents-1] 或 -1（无对抗）
        #
        # 构造二值 mask:  adv_mask[b, :, i, :] = 1  iff  i == adversary_id[b]
        # 利用广播完成向量化合并，避免 Python for 循环。
        # ------------------------------------------------------------------
        # adversary_ids: (bs,)
        adversary_ids = batch["adversary_id"][:, 0].squeeze(-1).long()  # (bs,)

        # agent_range: (1, 1, n_agents, 1)  用于与 adversary_ids 比较
        agent_range = th.arange(self.n_agents, device=batch.device).view(1, 1, self.n_agents, 1)

        # adv_id_expanded: (bs, 1, 1, 1)  → 广播为 (bs, 1, n_agents, 1)
        adv_id_expanded = adversary_ids.view(bs, 1, 1, 1)

        # adv_mask: (bs, 1, n_agents, 1)  → 广播覆盖整个时序和动作维度
        # adversary_id == -1 时，adv_mask 全为 False，整体使用防御者动作
        adv_mask = (agent_range == adv_id_expanded).float()  # (bs, 1, n_agents, 1)

        # 合并：对抗者位置用 adv_actions，其余用 defender_actions
        joint_actions = defender_actions * (1.0 - adv_mask) + adv_actions * adv_mask
        # shape: (bs, max_t, n_agents, n_actions)

        # ------------------------------------------------------------------
        # Step 4：展平为 Critic 期望的输入格式
        # ------------------------------------------------------------------
        joint_flat = joint_actions.view(bs, max_t, -1)
        joint_flat = joint_flat.unsqueeze(2).expand(-1, -1, self.n_agents, -1)
        return joint_flat

    # ------------------------------------------------------------------
    #  Target network updates
    # ------------------------------------------------------------------

    def _update_targets(self):
        interval_or_tau = getattr(self.args, "target_update_interval_or_tau", 0)
        if interval_or_tau > 1:
            if (self.train_steps - self.last_target_update_step) / interval_or_tau >= 1.0:
                self._hard_update_targets()
                self.last_target_update_step = self.train_steps
        else:
            tau = interval_or_tau if interval_or_tau > 0 else 0.0
            if tau > 0:
                self._soft_update_targets(tau)

    def _hard_update_targets(self):
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.target_mac.load_state(self.mac)

    def _soft_update_targets(self, tau: float):
        # Critic
        for tp, p in zip(self.target_critic.parameters(), self.critic.parameters()):
            tp.data.copy_(tp.data * (1.0 - tau) + p.data * tau)

        # ✅ FIX: 分别软更新防御者和对抗者。
        #    原代码调用 target_mac.parameters() 和 mac.parameters()，
        #    而 parameters() 只返回防御者 agent 的参数，adv_agent 完全被遗漏。
        #    现在直接访问两个 agent 的参数，确保两者都被更新。
        for tp, p in zip(self.target_mac.agent.parameters(),
                         self.mac.agent.parameters()):
            tp.data.copy_(tp.data * (1.0 - tau) + p.data * tau)

        for tp, p in zip(self.target_mac.adv_agent.parameters(),
                         self.mac.adv_agent.parameters()):
            tp.data.copy_(tp.data * (1.0 - tau) + p.data * tau)

