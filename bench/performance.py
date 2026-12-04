"""Measure gradient evaluations per second and effective draws per second on this machine.

    python bench/performance.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

import eight_schools  # noqa: E402
import hierarchical_logistic  # noqa: E402
import models  # noqa: E402

import augurline as al  # noqa: E402


def grad_rate(pot: al.Potential, n: int = 2000) -> float:
    u = [0.1] * pot.dim
    start = time.perf_counter()
    for _ in range(n):
        pot.logp_and_grad(u)
    return n / (time.perf_counter() - start)


def main() -> None:
    cases = [
        ("normal-normal (1 param, 10 obs)", models.normal_normal, ()),
        ("regression (2 params, 6 obs)", models.regression, ()),
        ("eight schools non-centred (10 params)", eight_schools.non_centred, ()),
        ("hierarchical logistic (8 params, 60 obs)", hierarchical_logistic.model, hierarchical_logistic.simulate()),
    ]
    print(f"{'model':<44}{'grad evals/s':>13}{'NUTS s':>8}{'min ESS bulk':>13}{'ESS/s':>8}")
    for name, model, args in cases:
        pot = al.Potential(model, args)
        rate = grad_rate(pot, 500)
        post = al.MCMC(al.NUTS(), 500, 500, 4, seed=1).run(model, *args)
        ess = min(s["ess_bulk"] for s in post.summary().values())
        print(f"{name:<44}{rate:>13.0f}{post.seconds:>8.1f}{ess:>13.0f}{ess / post.seconds:>8.1f}")


if __name__ == "__main__":
    main()
