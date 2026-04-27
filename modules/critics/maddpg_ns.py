import torch as th
import torch.nn as nn
import torch.nn.functional as F
from modules.critics.mlp import MLP


class MADDPGCriticNS(nn.Module):
    def __init__(self, scheme, args):
        super(MADDPGCriticNS, self).__init__()
        self.args = args
        self.n_actions = args.n_actions
        self.n_agents = args.n_agents
        self.input_shape = self._get_input_shape(scheme) + self.n_actions * self.n_agents
        if self.args.obs_last_action:
            self.input_shape += self.n_actions
        self.output_type = "q"

       
        self.critics = nn.ModuleList(
            [MLP(self.input_shape, self.args.hidden_dim, 1) for _ in range(self.n_agents)]
        )

    def forward(self, inputs, actions):
        inputs = th.cat((inputs, actions), dim=-1)
        qs = []
        for i in range(self.n_agents):
            # inputs[:, :, i] → (bs, T, feat); MLP output → (bs, T, 1)
            q = self.critics[i](inputs[:, :, i])  # (bs, T, 1)
            qs.append(q)
        return th.cat(qs, dim=-1)  # (bs, T, n_agents)

    def _get_input_shape(self, scheme):
        # state
        input_shape = scheme["state"]["vshape"]
        # observation
        if self.args.obs_individual_obs:
            input_shape += scheme["obs"]["vshape"]
        return input_shape

