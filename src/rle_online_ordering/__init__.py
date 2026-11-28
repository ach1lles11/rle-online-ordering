from gymnasium.envs.registration import register

from .env import OnlineOrderingEnv
from .tasks import Task

ENV_ID = "OnlineOrdering-v0"

register(id=ENV_ID, entry_point="rle_online_ordering.env:OnlineOrderingEnv")

__all__ = ["ENV_ID", "OnlineOrderingEnv", "Task"]
