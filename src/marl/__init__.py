"""Independent PPO for the labor-replacing-AI game.

One policy per agent, one actor-critic per policy, a head per phase, hard
action masking, and credit assigned across turns rather than phase-steps.

    from marl import TrainConfig, PPOTrainer

    tcfg = TrainConfig(run_dir="runs/platform", learn="platform", updates=200)
    PPOTrainer(tcfg).run()

The command line is ``scripts/train_marl.py``; evaluation and head-to-head
comparison against :mod:`labor.policies` is ``scripts/eval_marl.py``.
"""

from marl.config import DEFAULT_ROSTER, TrainConfig
from marl.evaluate import (
    evaluate_checkpoint, evaluate_policies, format_table, head_to_head,
)
from marl.nets import AgentActorCritic
from marl.ppo import PPOTrainer, aggregate_diagnostics
from marl.spec import AgentSpec, PhaseSpec, build_agent_specs
from marl.vec import Context, RolloutPool

__all__ = [
    "TrainConfig", "DEFAULT_ROSTER", "PPOTrainer", "aggregate_diagnostics",
    "AgentActorCritic", "AgentSpec", "PhaseSpec", "build_agent_specs",
    "Context", "RolloutPool",
    "evaluate_checkpoint", "evaluate_policies", "head_to_head", "format_table",
]
