from .actor_critic_learner import ActorCriticVLearner
from .maddpg_learner import MADDPGLearner


REGISTRY = {}

REGISTRY["actor_critic_learner"] = ActorCriticVLearner
REGISTRY["maddpg_learner"] = MADDPGLearner
