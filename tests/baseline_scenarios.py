"""Scenarios played to pin the pre-collective game down to a number.

The golden file ``tests/data/baseline_none.json`` was produced by running
``play_all()`` against the code as it stood *before* the collective extension
existed.  ``tests/test_labor_collective.py`` replays the same scenarios with
``CollectiveMode.NONE`` and demands the identical result, which is the
strongest available form of "NONE reproduces today's game exactly".

Regenerating the golden file is only legitimate when the baseline game itself
is deliberately changed; it is not a way to make a failing test pass.
"""

from __future__ import annotations

import json
from pathlib import Path

from labor import GameConfig, LaborGame
from labor.driver import play_episode
from labor.policies import (
    AlwaysHirePlatform, ContractChasingWorker, GreedyPlatform, MyopicWorker,
    NeverTrainPlatform, WithholdingWorker, default_policies,
)
from stub_env import StubEnvironment

GOLDEN = Path(__file__).parent / "data" / "baseline_none.json"

#: The economic constants in force when the golden file was written, pinned
#: here ON PURPOSE.  This test exists to prove one thing: that the collective
#: code path leaves ``CollectiveMode.NONE`` behaving exactly as the game did
#: before collective action existed.  That claim is about CODE, not about
#: constants.  If these were left to inherit ``GameConfig``'s defaults, then
#: re-tuning any constant -- which happens often, and legitimately -- would
#: fail this test and look exactly like a regression in the collective code.
#: Pinning them keeps the test answering the question it was written to ask.
BASE = dict(
    min_wage=0.0,
    worker_cost=20.0,
    ai_cost=12.0,
    train_cost_per_sample=2.0,
    payment_mode="COMMISSION",
    max_ai_tests=0,
    contract_duration=10,
    recording_options=(3, 5, 10),
    lump_sum_options=(0.0, 25.0, 50.0, 100.0, 200.0),
    royalty_options=(0.0, 0.02, 0.05),
    termination_prob=0.02,
    initial_worker_eval_count=3,
    wage_options=(0.0, 22.0, 25.0, 27.0, 30.0, 33.0, 36.0, 42.0, 50.0),
)

#: (name, config keyword arguments, environment keyword arguments)
#: Scenario keywords override BASE.
SCENARIOS = (
    ("greedy", dict(n_workers=3, jobs_per_turn=3), dict(seed=7)),
    ("always_hire", dict(n_workers=4, jobs_per_turn=2),
     dict(seed=11, skills=(0.5, 0.7, 0.9, 0.95))),
    ("never_train", dict(n_workers=2, jobs_per_turn=4, payment_mode="FIXED",
                         wage_options=None), dict(seed=3)),
    ("rich_royalties", dict(n_workers=4, jobs_per_turn=4, contract_duration=4,
                            recording_options=(1, 2), royalty_options=(0.0, 0.1),
                            max_ai_tests=2), dict(seed=5)),
)

SEEDS = (0, 1, 2, 3, 4)


def _policies(name: str, cfg: GameConfig) -> dict:
    if name == "greedy":
        return default_policies(cfg, platform=GreedyPlatform(cfg, contract_choice=2))
    if name == "always_hire":
        return default_policies(cfg, platform=AlwaysHirePlatform(cfg, wage=50.0, contract_choice=1),
                                worker=ContractChasingWorker(cfg))
    if name == "never_train":
        return default_policies(cfg, platform=NeverTrainPlatform(cfg),
                                worker=WithholdingWorker(cfg))
    return default_policies(cfg, platform=AlwaysHirePlatform(cfg, n_tests=2,
                                                      contract_choice=1),
                            worker=MyopicWorker(cfg))


def play_all(extra_cfg: dict | None = None) -> dict:
    """Play every scenario at every seed and reduce it to JSON.

    ``extra_cfg`` is merged into each scenario's config, so the caller can
    ask for ``collective_mode="NONE"`` without the pre-change code -- which
    has no such field -- ever seeing it.
    """
    out: dict[str, dict] = {}
    for name, cfg_kw, env_kw in SCENARIOS:
        cfg = GameConfig(**{**BASE, **cfg_kw, **(extra_cfg or {})})
        for seed in SEEDS:
            env = StubEnvironment(n_workers=cfg.n_workers, **env_kw)
            game = LaborGame(env, cfg, max_turns=40)
            log = play_episode(game, _policies(name, cfg), seed=seed)
            out[f"{name}/{seed}"] = {
                "turns": log.turns,
                "platform_return": log.platform_return,
                "worker_returns": list(log.worker_returns),
                "discounted_platform_return": log.discounted_platform_return,
                "summary": log.summary,
            }
    return out


def load_golden() -> dict:
    return json.loads(GOLDEN.read_text())


def write_golden() -> dict:
    result = play_all()
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    return result


if __name__ == "__main__":       # pragma: no cover - a maintenance entry point
    write_golden()
    print(f"wrote {GOLDEN}")
