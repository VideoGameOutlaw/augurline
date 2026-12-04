"""Eight schools (Rubin 1981): the centred model makes NUTS diverge in the funnel; the non-centred one does not."""

import augurline as al
from augurline.tensor import Tensor

Y = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0]
SIGMA = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0]


def centred():
    mu = al.sample("mu", al.Normal(0.0, 5.0))
    tau = al.sample("tau", al.HalfNormal(5.0))
    with al.plate("schools", 8):
        theta = al.sample("theta", al.Normal(mu, tau))
        al.sample("y", al.Normal(theta, Tensor(SIGMA)), obs=Y)


def non_centred():
    mu = al.sample("mu", al.Normal(0.0, 5.0))
    tau = al.sample("tau", al.HalfNormal(5.0))
    with al.plate("schools", 8):
        z = al.sample("z", al.Normal(0.0, 1.0))
        theta = al.deterministic("theta", mu + tau * z)
        al.sample("y", al.Normal(theta, Tensor(SIGMA)), obs=Y)


if __name__ == "__main__":
    for name, model in [("centred", centred), ("non-centred", non_centred)]:
        post = al.MCMC(al.NUTS(target_accept=0.9), 500, 500, 4, seed=8).run(model)
        s = post.summary()
        print(f"{name}: {post.num_divergent()} divergent transitions of 2000, "
              f"BFMI {min(post.bfmi()):.2f}, {post.grad_evals / post.seconds:.0f} gradient evaluations/s")
        for label in ("mu", "tau", "theta[0]"):
            r = s[label]
            print(f"  {label:<9} mean {r['mean']:6.2f}  sd {r['sd']:5.2f}  ess_bulk {r['ess_bulk']:6.0f}"
                  f"  ess_tail {r['ess_tail']:6.0f}  rhat {r['rhat']:.3f}")
