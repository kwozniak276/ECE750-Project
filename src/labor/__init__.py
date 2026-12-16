"""The labor-replacing AI game: one platform, N workers, a task in between.

Workers earn wages doing jobs.  The platform pays them, and may also buy the
recordings of how they did it in order to train an AI that does the job
instead.  Whether a worker hands over that recording, what the platform has
to promise to get it, and who ends up with the surplus is the whole question.

    from labor import GameConfig, LaborGame
    from labor.envs import SyntheticWorkEnvironment
    from labor.policies import default_policies
    from labor.driver import play_episode

    cfg = GameConfig(n_workers=4, jobs_per_turn=4)
    game = LaborGame(SyntheticWorkEnvironment(n_workers=4), cfg)
    log = play_episode(game, default_policies(cfg), seed=0)

The production task is interchangeable: see :mod:`labor.environment` for what
a task has to provide, and :mod:`labor.envs` for the two that exist.
"""

from labor.config import COMMISSION, FIXED, CollectiveMode, GameConfig
from labor.actions import (
    COLLECTIVE, PLATFORM, CollectiveAction, Phase, PlatformMarketAction,
    PlatformPrepareAction, WorkerAcceptAction, WorkerMembershipAction,
    WorkerSubmitAction, worker_index, worker_name,
)
from labor.environment import WorkEnvironment, check_environment
from labor.game import InvalidActionError, LaborGame
from labor.observations import (
    CollectiveObservation, PlatformObservation, WorkerObservation,
)
from labor.state import ContractState, GameState, RunningStats

__all__ = [
    "GameConfig", "FIXED", "COMMISSION", "CollectiveMode",
    "LaborGame", "InvalidActionError",
    "Phase", "PLATFORM", "COLLECTIVE", "worker_name", "worker_index",
    "PlatformPrepareAction", "PlatformMarketAction",
    "WorkerAcceptAction", "WorkerSubmitAction",
    "WorkerMembershipAction", "CollectiveAction",
    "PlatformObservation", "WorkerObservation", "CollectiveObservation",
    "GameState", "RunningStats", "ContractState",
    "WorkEnvironment", "check_environment",
]
