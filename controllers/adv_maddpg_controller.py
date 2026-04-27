"""
MADDPG-compatible Multi-Agent Controller (Adapter MAC)

This controller adapts the standard BasicMAC interface to be compatible with
the parallel_runner's adversarial environment interface, which expects:
    select_actions() -> (actions, adv_actions, beliefs)

Design principles:
    1. NO belief network, NO VAE, NO trust-gated filters.
    2. Contains an independent adversary agent (same architecture as the
       defender) so that the adversary is trained jointly — matching the
       setup used by ADVMAC / SABER for fair comparison.
    3. Returns dummy (uniform) beliefs so the runner can log them without
       crashing.
"""

import torch as th
from components.action_selectors import REGISTRY as action_selector_REGISTRY
from modules.agents import REGISTRY as agent_REGISTRY


class ADVMADDPGMAC:
    """
    Multi-agent controller for MADDPG baseline.

    Key differences from ADVMAC:
        - No BayesianBeliefNetwork
        - No VAE / dynamics controller
        - Beliefs are uniform (no information)
        - Adversary agent is structurally identical to the defender agent
          and trained with the same RL signal (negative reward)
    """

    def __init__(self, scheme, groups, args, vae_controller=None):
        self.n_agents = args.n_agents
        self.args = args
        self.agent_output_type = args.agent_output_type

        # Action selector (soft_policies for MADDPG)
        self.action_selector = action_selector_REGISTRY[args.action_selector](args)

        # ------ Defender agent ------
        input_shape = self._get_input_shape(scheme)
        self._build_agents(input_shape)
        self.hidden_states = None

        # ------ Adversary agent (same architecture, independent params) ------
        self._build_adv_agents(input_shape)
        self.adv_hidden_states = None

    # ================================================================
    #  Public API — called by parallel_runner
    # ================================================================

    def select_actions(self, ep_batch, t_ep, t_env, bs_idx=None,
                       test_mode=False, mac_indices=None, **kwargs):
        """
        Returns (actions, adv_actions, beliefs) to satisfy the runner interface.

        kwargs may contain is_adversary_episode, agent_adversary_id, etc.
        which are consumed by the runner after this call — we don't need them
        internally because the runner handles action substitution.
        """
        avail_actions = ep_batch["avail_actions"][:, t_ep]

        # --- Defender forward pass ---
        agent_inputs = self._build_inputs(ep_batch, t_ep, mac_indices=mac_indices)
        bs = agent_inputs.shape[0] // self.n_agents

        # Hidden state slicing for parallel envs
        if mac_indices is not None:
            agent_indices = th.tensor(
                [i * self.n_agents + j for i in mac_indices for j in range(self.n_agents)],
                device=ep_batch.device
            )
            h_in = self.hidden_states.index_select(0, agent_indices)
        else:
            h_in = self.hidden_states.reshape(-1, self.hidden_states.shape[-1]) \
                if self.hidden_states is not None else None

        agent_outs, h_out = self.agent(agent_inputs, h_in)

        # Update hidden states
        if mac_indices is not None:
            self.hidden_states.index_copy_(0, agent_indices, h_out)
        else:
            self.hidden_states = h_out.view(bs, self.n_agents, -1)

        # Mask & select defender actions
        agent_outs_view = agent_outs.view(bs, self.n_agents, -1)
        avail = avail_actions[:bs] if avail_actions.shape[0] > bs else avail_actions

        masked_logits = agent_outs_view.clone()
        if getattr(self.args, "mask_before_softmax", True):
            masked_logits[avail == 0] = -1e10

        chosen_actions = self.action_selector.select_action(
            masked_logits, avail, t_env, test_mode=test_mode
        )

        # --- Adversary forward pass ---
        if mac_indices is not None:
            adv_h_in = self.adv_hidden_states.index_select(0, agent_indices)
        else:
            adv_h_in = self.adv_hidden_states.reshape(-1, self.adv_hidden_states.shape[-1]) \
                if self.adv_hidden_states is not None else None

        adv_outs, adv_h_out = self.adv_agent(agent_inputs, adv_h_in)

        if mac_indices is not None:
            self.adv_hidden_states.index_copy_(0, agent_indices, adv_h_out)
        else:
            self.adv_hidden_states = adv_h_out.view(bs, self.n_agents, -1)

        adv_outs_view = adv_outs.view(bs, self.n_agents, -1)
        masked_adv_logits = adv_outs_view.clone()
        if getattr(self.args, "mask_before_softmax", True):
            masked_adv_logits[avail == 0] = -1e10

        chosen_adv_actions = self.action_selector.select_action(
            masked_adv_logits, avail, t_env, test_mode=test_mode
        )

        # --- Dummy beliefs (uniform, no information) ---
        beliefs = th.ones(bs, self.n_agents, self.n_agents,
                          device=ep_batch.device) / self.n_agents

        return chosen_actions, chosen_adv_actions, beliefs

    def forward(self, ep_batch, t, test_mode=False):
        """
        Standard forward pass returning raw logits (NOT softmaxed).

        This is called by MADDPGLearner._build_policy_actions() and
        _build_target_joint_actions() (via target_actions).

        IMPORTANT: Returns raw logits so the learner can apply softmax once.
        """
        agent_inputs = self._build_inputs(ep_batch, t)
        agent_outs, self.hidden_states = self.agent(agent_inputs, self.hidden_states)

        # Apply action mask but do NOT softmax — let the learner handle that
        if self.agent_output_type == "pi_logits":
            avail_actions = ep_batch["avail_actions"][:, t]
            if getattr(self.args, "mask_before_softmax", True):
                reshaped_avail = avail_actions.reshape(ep_batch.batch_size * self.n_agents, -1)
                agent_outs[reshaped_avail == 0] = -1e10

        return agent_outs.view(ep_batch.batch_size, self.n_agents, -1)

    def target_actions(self, ep_batch, t):
        """
        Compute target actions (soft / Gumbel-softmax) for target critic.
        Returns one-hot-like soft actions: (bs, n_agents, n_actions).
        """
        logits = self.forward(ep_batch, t, test_mode=True)
        # Use softmax to get soft actions for the target critic
        soft_actions = th.softmax(logits, dim=-1)
        return soft_actions

    # ================================================================
    #  Hidden state management
    # ================================================================

    def init_hidden(self, batch_size):
        """Initialize hidden states for both defender and adversary agents."""
        if self.args.agent == "rnn_ns":
            self.hidden_states = self.agent.init_hidden().repeat(
                batch_size * self.n_agents, 1
            )
            self.adv_hidden_states = self.adv_agent.init_hidden().repeat(
                batch_size * self.n_agents, 1
            )
        else:
            self.hidden_states = self.agent.init_hidden().unsqueeze(0).repeat(
                batch_size, self.n_agents, 1
            )
            self.adv_hidden_states = self.adv_agent.init_hidden().unsqueeze(0).repeat(
                batch_size, self.n_agents, 1
            )

    # ================================================================
    #  Build inputs (simplified — no VAE, no belief)
    # ================================================================

    def _build_inputs(self, batch, t_ep, mac_indices=None):
        """
        Build agent inputs compatible with both rollout and training.
        No VAE features, no belief concatenation.
        """
        bs = batch.batch_size
        inputs = []

        inputs.append(batch["obs"][:, t_ep])

        if self.args.obs_last_action:
            if t_ep == 0:
                inputs.append(th.zeros_like(batch["actions_onehot"][:, t_ep]))
            else:
                inputs.append(batch["actions_onehot"][:, t_ep - 1])

        if self.args.obs_agent_id:
            inputs.append(
                th.eye(self.n_agents, device=batch.device)
                .unsqueeze(0).expand(bs, -1, -1)
            )

        # Flatten: (bs * n_agents, input_dim)
        inputs = th.cat([x.reshape(bs * self.n_agents, -1) for x in inputs], dim=1)
        return inputs

    def _get_input_shape(self, scheme):
        input_shape = scheme["obs"]["vshape"]
        if self.args.obs_last_action:
            input_shape += scheme["actions_onehot"]["vshape"][0]
        if self.args.obs_agent_id:
            input_shape += self.n_agents
        return input_shape

    # ================================================================
    #  Agent construction
    # ================================================================

    def _build_agents(self, input_shape):
        self.agent = agent_REGISTRY[self.args.agent](input_shape, self.args)

    def _build_adv_agents(self, input_shape):
        adv_agent_type = getattr(self.args, "adv_agent", self.args.agent)
        self.adv_agent = agent_REGISTRY[adv_agent_type](input_shape, self.args)

    # ================================================================
    #  Parameter access (for optimizer and target network)
    # ================================================================

    def parameters(self):
        return self.agent.parameters()

    def adv_parameters(self):
        return self.adv_agent.parameters()

    # ================================================================
    #  Serialization
    # ================================================================

    def cuda(self):
        self.agent.to(self.args.device)
        self.adv_agent.to(self.args.device)

    def save_models(self, path):
        th.save(self.agent.state_dict(), f"{path}/agent.th")
        th.save(self.adv_agent.state_dict(), f"{path}/adv_agent.th")

    def load_models(self, path):
        self.agent.load_state_dict(
            th.load(f"{path}/agent.th", map_location=lambda s, l: s)
        )
        self.adv_agent.load_state_dict(
            th.load(f"{path}/adv_agent.th", map_location=lambda s, l: s)
        )

    def load_state(self, other_mac):
        """Used by target MAC to copy weights from the online MAC."""
        self.agent.load_state_dict(other_mac.agent.state_dict())
        self.adv_agent.load_state_dict(other_mac.adv_agent.state_dict())
