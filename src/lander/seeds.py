"""Seed blocks, kept disjoint on purpose.

A seed *is* a task: the same seed gives every worker and every model the same
randomized initial conditions.  Calibration, demonstration and evaluation draw
from blocks that never overlap, so nothing a model is evaluated on was ever
bought from a worker.
"""

CALIBRATION = range(0, 10_000)
DEMO = range(100_000, 200_000)
EVAL = range(900_000, 1_000_000)


def take(block: range, n: int, offset: int = 0) -> list[int]:
    """The first ``n`` seeds of a block, after skipping ``offset``.

    Nested by construction: ``take(DEMO, 5)`` is a prefix of ``take(DEMO, 10)``,
    which is what makes the learning-curve datasets nested.
    """
    start = block.start + offset
    stop = start + n
    if stop > block.stop:
        raise ValueError(f"seed block exhausted: need {stop}, block ends {block.stop}")
    return list(range(start, stop))
