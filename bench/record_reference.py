"""Record posterior moments from the Python engine for the page's TypeScript NUTS to be tested against.

    python bench/record_reference.py web/test/reference.json

Seeds cannot match across languages, so the TypeScript test compares means
within Monte Carlo standard errors and standard deviations within 10%.
"""

from __future__ import annotations

import json
import math
import sys

import augurline as al
from augurline import diagnostics as D
from augurline.tensor import Tensor

Y = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0]
SIGMA = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0]


def banana():
    a = al.sample("a", al.Normal(0.0, 1.0))
    al.sample("b", al.Normal(a * a - 1.0, 1.0))


def correlated():
    al.sample("q", al.MultivariateNormal([0.0, 0.0], covariance=[[1.0, 0.9], [0.9, 1.0]]))


def eight_schools():
    mu = al.sample("mu", al.Normal(0.0, 5.0))
    tau = al.sample("tau", al.HalfNormal(5.0))
    with al.plate("schools", 8):
        z = al.sample("z", al.Normal(0.0, 1.0))
        al.sample("y", al.Normal(mu + tau * z, Tensor(SIGMA)), obs=Y)


MODELS = {
    "banana": (banana, [("a", 0), ("b", 0)]),
    "correlated": (correlated, [("q", 0), ("q", 1)]),
    "eight_schools": (eight_schools, [("mu", 0), ("tau", 0), ("z", 0)]),
}


def main() -> None:
    out = {}
    for name, (model, comps) in MODELS.items():
        post = al.MCMC(al.NUTS(), 1000, 1000, 4, seed=2026).run(model)
        rows = {}
        for site, i in comps:
            ch = post.chains(site, i)
            flat = [v for c in ch for v in c]
            m = math.fsum(flat) / len(flat)
            sd = math.sqrt(math.fsum((v - m) ** 2 for v in flat) / (len(flat) - 1))
            rows[f"{site}[{i}]"] = {"mean": m, "sd": sd, "mcse": D.mcse_mean(ch), "rhat": D.rhat(ch),
                                    "ess_bulk": D.ess_bulk(ch)}
        out[name] = {"quantities": rows, "divergent": post.num_divergent(),
                     "grad_evals_per_s": post.grad_evals / post.seconds}
        print(name, json.dumps(rows), file=sys.stderr)
    with open(sys.argv[1], "w") as f:
        json.dump({"engine": "augurline (Python)", "chains": 4, "warmup": 1000, "draws": 1000, "models": out},
                  f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
