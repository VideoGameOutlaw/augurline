"""A Poisson change-point model solved exactly by enumeration.

Rates before and after the switch have Gamma(a, b) priors and are integrated
out in closed form (a Gamma-Poisson marginal), so the only latent variable is
the discrete switch time, and enumeration gives its exact posterior.
"""

import math

import augurline as al
from augurline.rng import Rng
from augurline.special import lgamma

A, B = 2.0, 0.5


def simulate(T=40, switch=23, before=4.0, after=1.2):
    rng = Rng("changepoint")
    return [float(rng.poisson(before if t < switch else after)) for t in range(T)]


def segment_evidence(counts):
    """log of the integral over lambda of prod Poisson(y | lambda) Gamma(lambda | A, B)."""
    n, s = len(counts), sum(counts)
    return (A * math.log(B) - lgamma(A) + lgamma(A + s) - (A + s) * math.log(B + n)
            - sum(lgamma(c + 1) for c in counts))


def model(counts):
    T = len(counts)
    tau = al.sample("tau", al.Categorical([1.0] * (T - 1)))
    k = int(tau.item()) + 1  # the switch happens after day k, so both segments are non-empty
    al.factor("before", segment_evidence(counts[:k]))
    al.factor("after", segment_evidence(counts[k:]))


if __name__ == "__main__":
    counts = simulate()
    res = al.enumerate_posterior(model, counts)
    marg = res.marginal("tau")
    best = sorted(marg.items(), key=lambda kv: -kv[1])[:5]
    print("counts:", " ".join(str(int(c)) for c in counts))
    print("most probable switch days (first day at the new rate, counting from day 0; the truth is 23):")
    for t, p in best:
        print(f"  day {int(t) + 1:3d}  p = {p:.3f}")
    print(f"posterior mean switch day {res.expectation('tau') + 1:.2f}; log evidence {res.log_evidence:.3f}")
