"""Interchangeable production tasks.

``CalibratedWorkEnvironment`` replays measured LunarLander behaviour from a
lookup table: microseconds a turn, and nothing in it invented.  Use it to
study the economics.  ``LunarWorkEnvironment`` is the real task: about a
second a turn once retraining starts, and the only place a headline number
should come from.  The game cannot tell them apart.
"""

from labor.envs.calibrated import (
    CalibratedWorkEnvironment, SurrogateJob, SurrogateModel,
)

__all__ = ["CalibratedWorkEnvironment", "SurrogateJob", "SurrogateModel",
           "LunarWorkEnvironment", "RewardValuation", "SuccessValuation"]


def __getattr__(name):
    # Imported lazily: the LunarLander backend pulls in torch and Box2D, and
    # the surrogate should not pay for that.
    if name in ("LunarWorkEnvironment", "RewardValuation", "SuccessValuation"):
        from labor.envs import lunar
        return getattr(lunar, name)
    raise AttributeError(name)
