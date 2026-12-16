#!/usr/bin/env python
"""Run the whole collective-action study unattended, and survive being killed.

    .venv/bin/python scripts/run_sweep.py

Five scenarios (NONE, DATA_STRIKE, COORDINATED_ENTRY, ROYALTY_POOL,
WAGE_STRIKE) at three seeds, every agent learning, plus a final evaluation of
each against the hand-coded policies.

Staged, deliberately: **all five scenarios at seed 1 finish before seed 2
starts**.  An interruption after the first stage therefore leaves a complete
set of results rather than three seeds of one scenario and nothing of the
rest.

Re-runnable, deliberately: launching it again resumes every run that is
unfinished and skips every run that is done.  A run is "done" when its
``DONE`` marker exists; an unfinished run restarts from its last checkpoint,
which is written every ``--checkpoint-every`` updates.  Nothing needs to be
cleaned up by hand between attempts, and no prompt is ever shown.

Concurrency is chosen for a laptop with 11 physical cores: two runs at a
time, five rollout processes each, which is ten busy cores and leaves one for
the two parent processes doing the PPO updates.  Running all five scenarios
at once would oversubscribe by a factor of five and finish no sooner.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PYTHON = str(ROOT / ".venv/bin/python")

SCENARIOS = ("NONE", "DATA_STRIKE", "COORDINATED_ENTRY", "ROYALTY_POOL",
             "WAGE_STRIKE")
SEEDS = (1, 2, 3)


# --------------------------------------------------------------------- #

def run_dir(root: Path, scenario: str, seed: int) -> Path:
    return root / f"{scenario}_s{seed}"


def is_done(d: Path) -> bool:
    return (d / "DONE").exists()


def can_resume(d: Path) -> bool:
    return (d / "ckpt_latest.pt").exists()


def train_command(args, scenario: str, seed: int, d: Path) -> list[str]:
    cmd = [PYTHON, str(HERE / "train_marl.py"),
           "--run-dir", str(d),
           "--updates", str(args.updates),
           "--procs", str(args.procs),
           "--checkpoint-every", str(args.checkpoint_every),
           "--torch-threads", "2"]
    if can_resume(d):
        # Resume reads everything else back out of the checkpoint.
        return cmd + ["--resume"]
    cmd += [
        "--learn", args.learn,
        "--collective-mode", scenario,
        "--roster", args.roster,
        "--episodes-per-update", str(args.episodes_per_update),
        "--horizon", str(args.horizon),
        "--horizon-mode", "hazard",
        "--lr", str(args.lr),
        "--entropy-coef", str(args.entropy_coef),
        "--entropy-coef-final", str(args.entropy_coef_final),
        "--seed", str(seed),
        "--log-every", "5",
    ]
    # The two audit findings.  Both are flags, so the separate royalty study
    # is `--royalty-contracts` away rather than an edit to this file.
    if scenario != "NONE":
        if not args.royalty_contracts:
            cmd.append("--no-royalty-contracts")
        if not args.platform_sees_membership:
            cmd.append("--hide-membership")
    return cmd


def eval_command(args, d: Path) -> list[str]:
    return [PYTHON, str(HERE / "eval_marl.py"),
            str(d / "ckpt_final.pt"),
            "--episodes", str(args.eval_episodes),
            "--procs", str(args.procs),
            "--json", str(d / "eval.json")]


# --------------------------------------------------------------------- #

class Job:
    """One (scenario, seed): train to completion, then evaluate."""

    def __init__(self, args, scenario: str, seed: int) -> None:
        self.args = args
        self.scenario = scenario
        self.seed = seed
        self.dir = run_dir(Path(args.runs), scenario, seed)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log = open(self.dir / "run.log", "a", buffering=1)
        self.proc: subprocess.Popen | None = None
        self.stage = "train"
        self.t0 = time.time()

    @property
    def name(self) -> str:
        return f"{self.scenario}_s{self.seed}"

    def start(self, cmd: list[str]) -> None:
        self.log.write(f"\n=== {time.strftime('%F %T')}  {' '.join(cmd)}\n")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT,
                                     cwd=str(ROOT), env=child_env())

    def begin(self) -> None:
        verb = "resuming" if can_resume(self.dir) else "starting"
        say(f"{self.name}: {verb} training -> {self.dir}/run.log")
        self.start(train_command(self.args, self.scenario, self.seed, self.dir))

    def poll(self) -> bool:
        """True when the whole job is finished (or has given up)."""
        if self.proc is None or self.proc.poll() is None:
            return False
        rc = self.proc.returncode
        if self.stage == "train":
            if rc != 0:
                say(f"{self.name}: training exited {rc}; "
                    f"see {self.dir}/run.log.  It will be retried on the next "
                    f"launch, from its last checkpoint.")
                return True
            if not (self.dir / "ckpt_final.pt").exists():
                say(f"{self.name}: training finished but wrote no final "
                    f"checkpoint; skipping evaluation")
                return True
            say(f"{self.name}: trained in {mins(time.time() - self.t0)}; "
                f"evaluating")
            self.stage = "eval"
            self.start(eval_command(self.args, self.dir))
            return False
        if rc != 0:
            say(f"{self.name}: evaluation exited {rc}; training is kept")
        (self.dir / "DONE").write_text(
            json.dumps({"finished": time.strftime("%F %T"),
                        "seconds": round(time.time() - self.t0, 1),
                        "eval_ok": rc == 0}) + "\n")
        say(f"{self.name}: DONE in {mins(time.time() - self.t0)}")
        return True

    def close(self) -> None:
        try:
            self.log.close()
        except Exception:
            pass


def child_env() -> dict:
    env = dict(os.environ)
    # Each rollout process is single-threaded on purpose; the parallelism is
    # across episodes, not inside a 64-unit matmul.
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env.setdefault(k, "1")
    return env


def say(msg: str) -> None:
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def mins(sec: float) -> str:
    return f"{sec / 60:.1f} min"


# --------------------------------------------------------------------- #

def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="runs/sweep",
                   help="directory the per-run directories live under")
    p.add_argument("--scenarios", default=",".join(SCENARIOS))
    p.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    p.add_argument("--learn", default="all")
    p.add_argument("--roster", default="worker_t3,worker_t4,worker_t5,reference")
    p.add_argument("--updates", type=int, default=400)
    p.add_argument("--episodes-per-update", type=int, default=32)
    p.add_argument("--horizon", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--entropy-coef-final", type=float, default=0.002)
    p.add_argument("--checkpoint-every", type=int, default=10)
    p.add_argument("--eval-episodes", type=int, default=400)
    p.add_argument("--concurrency", type=int, default=2,
                   help="runs in flight at once")
    p.add_argument("--procs", type=int, default=5,
                   help="rollout processes per run")
    p.add_argument("--royalty-contracts", action="store_true",
                   help="leave royalty-bearing contracts in the platform's "
                        "options (the separate royalty experiment)")
    p.add_argument("--platform-sees-membership", action="store_true",
                   help="let the platform see who joined the collective")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    root = Path(args.runs)
    root.mkdir(parents=True, exist_ok=True)

    say(f"sweep: {len(scenarios)} scenarios x {len(seeds)} seeds, "
        f"{args.concurrency} at a time, {args.procs} rollout procs each")
    say(f"runs under {root.resolve()}")

    t_sweep = time.time()
    for stage, seed in enumerate(seeds, start=1):
        pending = [s for s in scenarios if not is_done(run_dir(root, s, seed))]
        skipped = len(scenarios) - len(pending)
        say(f"--- stage {stage}/{len(seeds)}: seed {seed}, "
            f"{len(pending)} to run, {skipped} already done")
        if args.dry_run:
            for s in pending:
                print("   ", " ".join(train_command(
                    args, s, seed, run_dir(root, s, seed))))
            continue
        run_stage(args, pending, seed, t_sweep)
        say(f"--- stage {stage} complete ({mins(time.time() - t_sweep)} "
            f"since launch)")

    say(f"sweep finished in {mins(time.time() - t_sweep)}")
    summarize(root, scenarios, seeds)
    return 0


def run_stage(args, scenarios: list[str], seed: int, t_sweep: float) -> None:
    """Keep ``--concurrency`` jobs in flight until this stage is empty."""
    queue = list(scenarios)
    live: list[Job] = []
    while queue or live:
        while queue and len(live) < max(1, args.concurrency):
            job = Job(args, queue.pop(0), seed)
            job.begin()
            live.append(job)
        time.sleep(5)
        for job in list(live):
            if job.poll():
                job.close()
                live.remove(job)


def summarize(root: Path, scenarios, seeds) -> None:
    print("\nscenario            seed  updates  status")
    print("-" * 52)
    for s in scenarios:
        for seed in seeds:
            d = run_dir(root, s, seed)
            n = 0
            m = d / "metrics.jsonl"
            if m.exists():
                try:
                    n = sum(1 for _ in m.open())
                except OSError:
                    n = 0
            status = ("done" if is_done(d) else
                      "incomplete" if n else "not started")
            print(f"{s:<20}{seed:>4}{n:>9}  {status}")
    print("\nRelaunch this script to resume anything marked incomplete.")


if __name__ == "__main__":
    raise SystemExit(main())
