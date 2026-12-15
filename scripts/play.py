#!/usr/bin/env python3
"""Watch a worker or a trained model fly, on screen or to an mp4.

Rendering is off everywhere else in this project; this script is the one place
it is on, and nothing it does feeds back into the experiment.

    .venv/bin/python scripts/play.py --worker reference --episodes 3
    .venv/bin/python scripts/play.py --model models/worker_t5_n200_s0.pt --video reports/ai.mp4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from lander import seeds as S
from lander.policy import BCPolicy, RandomPolicy
from lander.rollout import make_env, rollout
from lander.workers import BASE_PARAMS, Worker, load_workers


def build_policy(args):
    if args.model:
        return BCPolicy.load(args.model)
    if args.worker == "random":
        return RandomPolicy()
    if Path(args.workers).exists():
        pool = {w.name: w for w in load_workers(args.workers)}
        if args.worker in pool:
            return pool[args.worker]
    if args.worker == "reference":
        return Worker("reference", BASE_PARAMS)
    raise SystemExit(f"no such worker {args.worker!r}; run calibrate_workers.py first")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", default="reference",
                    help="worker name from data/workers.json, or 'random'")
    ap.add_argument("--model", default=None, help="a trained .pt to fly instead")
    ap.add_argument("--workers", default="data/workers.json")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=None,
                    help="first task seed; defaults to the held-out eval block")
    ap.add_argument("--video", default=None, help="write an mp4 here instead of a window")
    ap.add_argument("--fps", type=int, default=50)
    args = ap.parse_args()

    policy = build_policy(args)
    name = getattr(policy, "name", "policy")
    start = args.seed if args.seed is not None else S.EVAL.start
    task_seeds = list(range(start, start + args.episodes))

    if args.video:
        import imageio.v2 as imageio

        Path(args.video).parent.mkdir(parents=True, exist_ok=True)
        env = make_env(render_mode="rgb_array")
        frames: list[np.ndarray] = []
        try:
            rng = np.random.default_rng(0)
            for s in task_seeds:
                obs, _ = env.reset(seed=int(s))
                done = False
                total = 0.0
                while not done:
                    frames.append(env.render())
                    obs, r, term, trunc, _ = env.step(int(policy.act(obs, rng)))
                    total += float(r)
                    done = term or trunc
                frames.extend([env.render()] * 15)  # hold on the last frame
                print(f"seed {s}: reward {total:8.1f}")
        finally:
            env.close()
        imageio.mimsave(args.video, frames, fps=args.fps, macro_block_size=1)
        print(f"wrote {args.video} ({len(frames)} frames)")
        return

    env = make_env(render_mode="human")
    try:
        rng = np.random.default_rng(0)
        for s in task_seeds:
            ep = rollout(policy, s, env=env, rng=rng)
            print(f"{name}  seed {s}: reward {ep.reward:8.1f}  "
                  f"{ep.outcome}  {ep.steps} steps")
    finally:
        env.close()


if __name__ == "__main__":
    main()
