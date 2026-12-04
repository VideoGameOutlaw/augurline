# Augurline

Augurline is a probabilistic programming system in pure Python: you write a model as an ordinary function, and it gives you NUTS, HMC, random-walk Metropolis, ADVI, particle filters and exact enumeration, with the diagnostics and calibration tests that tell you whether to believe the answer.

[Open the live demo](https://videogameoutlaw.github.io/augurline/)

![The demo page: four NUTS chains on a banana-shaped target, with trajectories drawn as constellations, trace plots, rank plots and an R-hat and ESS table.](docs/page.png)

> Built by Claude Opus 5.5, published as an experiment.

Python 3.12 or later, standard library only. Nothing is imported at run time that does not ship with Python.

## Features

- **Reverse-mode automatic differentiation** on a small dense ndarray of its own: shapes, NumPy broadcasting, matmul, reductions, logsumexp, gather, triangular solve. Every operation is checked against central finite differences.
- **A modelling language with effect handlers**, in the style of Pyro and NumPyro: `sample`, `observe`, `param`, `deterministic`, `factor`, `plate`, and the handlers `trace`, `seed`, `condition`, `substitute`, `replay`, `block`, `scale`.
- **Automatic transforms** of constrained latent variables to unconstrained space (log, logit and interval, stick-breaking for the simplex, canonical partial correlations for Cholesky factors of correlation matrices), each with a log-Jacobian checked against a numerically differentiated determinant.
- **Fifteen distributions** with log densities, exact samplers and supports: Normal, HalfNormal, LogNormal, Exponential, Gamma (Marsaglia and Tsang, with the boost for shape below 1), Beta, Dirichlet, Bernoulli, Binomial, Poisson (Knuth below 10, Hörmann's PTRS above), Categorical, StudentT, Cauchy, MultivariateNormal (Cholesky) and LKJCholesky. Log-gamma and digamma are written out and tested against `math.lgamma` and known values.
- **Inference**: multinomial NUTS as in Stan, with dual-averaging step size and a windowed diagonal metric; static HMC and random-walk Metropolis as baselines; mean-field and full-rank ADVI with the reparameterisation gradient; a bootstrap particle filter with adaptive systematic resampling; and exact enumeration for small discrete models.
- **Diagnostics** after Vehtari et al. (2021): split and rank-normalised R-hat, bulk and tail ESS, MCSE of the mean and the variance, divergences, energy BFMI. R-hat and ESS agree with an independent transcription of ArviZ's definitions to 1e-9; constant or too-short chains give nan rather than an error.
- **Correctness checks that know the answer**: five conjugate models against their closed-form posteriors, simulation-based calibration with a chi-square test, and twelve planted bugs that the test suite must catch.
- **A static page** that runs a TypeScript port of the NUTS sampler live, tested against recorded runs of the Python engine.

## Quick start

```
pip install -e .
python examples/eight_schools.py
```

```python
import augurline as al

def model(y):
    mu = al.sample("mu", al.Normal(0.0, 10.0))
    sigma = al.sample("sigma", al.HalfNormal(5.0))       # positive: sampled as log(sigma)
    with al.plate("data", len(y)):
        al.sample("y", al.Normal(mu, sigma), obs=y)

post = al.MCMC(al.NUTS(), num_warmup=500, num_samples=500, num_chains=4, seed=1).run(model, [1.2, 0.3, 2.2, 1.9])
print(post.table())                  # mean, sd, quantiles, MCSE, bulk and tail ESS, R-hat
print(post.num_divergent(), post.bfmi())

vi = al.advi(model, [1.2, 0.3, 2.2, 1.9], full_rank=True)
print(vi.mean, vi.covariance())     # Gaussian in unconstrained space

def coin():
    z = al.sample("z", al.Bernoulli(0.3))
    al.sample("y", al.Bernoulli(0.2 + 0.7 * z), obs=1.0)

print(al.enumerate_posterior(coin).marginal("z"))   # {0.0: 0.341..., 1.0: 0.658...}
```

The examples, each a single file:

| file | shows |
|---|---|
| `examples/eight_schools.py` | centred against non-centred eight schools: 171 divergences against 0, tau's bulk ESS 10 against 1215 (on the machine below; other platforms give different, equally valid chains) |
| `examples/hierarchical_logistic.py` | varying intercepts with a `plate`, `deterministic` sites, NUTS and ADVI |
| `examples/changepoint.py` | a Poisson change point with the rates integrated out, solved exactly by enumeration |
| `examples/state_space_smc.py` | a particle filter against the Kalman filter, then stochastic volatility |
| `examples/gaussian_mixture.py` | label switching: chains split across mirror modes (R-hat 1.53) until the means are ordered (1.00) |

## How it works

**Autodiff.** A `Tensor` holds a flat row-major list of floats and a shape. Each operation records its parents and a closure for its vector-Jacobian product. `backward()` sorts the graph once and runs the closures in reverse, summing gradients over broadcast axes.

**Models and handlers.** `sample` builds a message and passes it through a stack of handlers, innermost first. `seed` supplies randomness, `condition` fixes data, `substitute` fixes latent values, `trace` records every site. Inference is built from these: the log density of a model at a point is "substitute the point, trace the run, add up the site log densities".

**Unconstrained space.** `Potential` traces the model once to find the continuous latent sites and their supports, picks a bijection for each, and lays them out in one flat vector. Its log density is log p(x(u), data) + log |det dx/du|. For the simplex it uses Stan's stick-breaking: z_k = sigmoid(u_k − log(K − k)), x_k = z_k (1 − x_1 − … − x_{k−1}).

**NUTS.** Each transition draws a momentum, then doubles a trajectory forwards or backwards at random. Inside a subtree the candidate point is chosen with probability proportional to exp(−H) (multinomial sampling); between the old tree and the new subtree the choice is biased towards the new one. Doubling stops at a U-turn under the generalised criterion (Betancourt 2017), checked across the whole tree and across the two halves at every level, or when the energy error exceeds 1000 (a divergence). Warm-up follows Stan exactly: a 75-iteration initial buffer, metric windows of 25, 50, 100, … iterations whose regularised sample variance becomes the diagonal inverse metric, and a 50-iteration terminal buffer, with dual averaging of the log step size towards an acceptance statistic of 0.8 restarted at every window.

**ADVI.** The approximation is Gaussian in unconstrained space. The ELBO gradient comes from autodiff through u = μ + L ε; the entropy is the sum of log diag L. Adam with a decaying step size, and the last 20% of iterates averaged.

**Particle filter.** Proposals from the transition, weights from the observation density, systematic resampling when the effective sample size drops below half. The product of mean weights is an unbiased estimate of the marginal likelihood.

**Diagnostics.** Ranks are pooled over chains, ties averaged, and mapped through the inverse normal CDF with Blom's offset; R-hat is the larger of the split R-hat of those values and of the folded values. ESS uses Geyer's initial monotone sequence on the multi-chain autocorrelation.

The maths, with references, is in [docs/DESIGN.md](docs/DESIGN.md).

## Correctness

Tolerances come from Monte Carlo standard errors, seeds are fixed, and nothing is re-run until it passes.

- **Conjugate posteriors.** Normal-normal, beta-binomial, gamma-Poisson, Dirichlet-categorical and Bayesian linear regression with known noise. Each posterior mean must be within 4.5 MCSE of the closed form and each variance within 4.5 MCSE of the variance (the MCSE of the variance uses the ESS of the squared deviations). NUTS, HMC and random-walk Metropolis are all checked.
- **Simulation-based calibration.** `run_sbc` draws parameters from the prior and data from the likelihood, fits, and ranks the truth among the posterior draws. A chi-square test on the rank histogram passes for exact posterior draws and for NUTS, and fails (p < 0.001) for an overconfident posterior and for NUTS with the log-Jacobian left out. A slow job runs SBC with 200 replicates for a non-centred hierarchical model and a beta-Bernoulli model under NUTS, HMC and random-walk Metropolis. The centred version of the hierarchical model fails SBC under NUTS with a 200-iteration warm-up (p = 4e-8 for tau; the truth falls below most draws in 48 of 200 replicates): the sampler never reaches the funnel's neck, so small values of tau are under-represented. That is the known pathology of centred hierarchies, which the eight-schools example also shows through divergences, and it is why the test uses the non-centred form.
- **Planted bugs.** `python bench/planted_bugs.py` copies the project, plants one bug at a time and runs the tests that should catch it. All twelve are caught:

| planted bug | caught by |
|---|---|
| missing log-Jacobian | potential density test, gamma-Poisson posterior |
| leapfrog full step instead of half step | energy error no longer second order |
| step-size adaptation aims at 0.6 | realised acceptance too low |
| gamma sampler boost wrong for shape < 1 | Kolmogorov-Smirnov test at shape 0.4 |
| R-hat on unsplit chains | two chains with opposite trends |
| ESS drops the −1 in tau | ESS of independent draws halves |
| stick-breaking Jacobian misses a term | numerical Jacobian determinant |
| NUTS weights use H − H0 | normal-normal posterior |
| Lanczos g off by one half | `math.lgamma` comparison |
| product rule drops a term | finite-difference gradients |
| particle weights not reset after resampling | Kalman filter comparison |
| Gamma log density uses scale as rate | closed-form density values |

- **Other exact checks.** Every continuous density integrates to 1 (Simpson's rule), every discrete mass sums to 1, sampler moments match within five standard errors, the leapfrog energy error shrinks by four when the step halves, the particle filter's evidence and filtered means match the Kalman filter, full-rank ADVI recovers a Gaussian posterior's covariance, and mean-field ADVI gives variance 1/Λ_ii (smaller than the true marginal variance) as theory says it must. One NUTS transition started from exact draws of a correlated Gaussian leaves them exactly distributed (which exercises detailed balance of the tree, the multinomial choice and every U-turn check), and NUTS run on the unconstrained prior of HalfNormal, LogNormal, Exponential, Gamma, Beta, Dirichlet and LKJCholesky sites recovers each prior's mean and variance within 4.5 MCSE, which a wrong log-Jacobian anywhere would break.

### What is bit-reproducible

Each chain gets its own `random.Random` (Mersenne Twister) seeded from a string, which Python hashes with SHA-512, so the uniform stream is identical on every platform; a test pins the first values. Normal, gamma and other variates pass uniforms through `math.log`, `math.exp`, `math.sin` and friends, which come from the platform's libm and can differ in the last bit. Within one machine the same seed gives identical draws (tested). Across machines, short runs agree to the last few ulps, but a long Hamiltonian trajectory can amplify a one-ulp difference, so two platforms may produce different (equally valid) chains. The tests therefore check statistics with MCSE tolerances, never exact draws, except for the uniform stream itself.

## Measured results

On an Intel Xeon E5-1680 v2 (3.0 GHz, 2013), Python 3.14, one core, from `python bench/performance.py` (4 chains, 500 warm-up and 500 draws each):

| model | gradient evaluations/s | NUTS run time | min bulk ESS | ESS/s |
|---|---:|---:|---:|---:|
| normal-normal, 1 parameter, 10 observations | 3289 | 3.5 s | 887 | 254.8 |
| regression, 2 parameters, 6 observations | 2722 | 11.6 s | 465 | 40.1 |
| eight schools non-centred, 10 parameters | 1600 | 29.2 s | 941 | 32.2 |
| hierarchical logistic, 8 parameters, 60 observations | 636 | 71.5 s | 792 | 11.1 |

This is slow. Stan or NumPyro evaluate these gradients hundreds to thousands of times faster. Every tensor operation here is a Python loop over a Python list, and the graph is rebuilt on every evaluation. Augurline is for reading, teaching and testing inference algorithms on small models, not for production work.

The fast test suite (152 tests) takes about 140 s on the same machine; the planted-bug script about 15 s.

## Run the tests

```
pip install -e ".[dev]"
python -m pytest -q                 # fast suite
python -m pytest -q -m slow         # simulation-based calibration, about 13 minutes here
python bench/planted_bugs.py        # every planted bug must be caught
ruff check src tests bench examples && mypy
```

The page lives in `web/` (source in `web/src`, built into `web/dist`):

```
cd web
npm ci
npx tsc --noEmit
npm test                            # TypeScript NUTS against reference.json from the Python engine
sh build.sh                         # strips types with Node's built-in stripper; no bundler
npx playwright test                 # 375 px and 1024 px, fallback fonts, controls by role and name
```

`python bench/record_reference.py web/test/reference.json` re-records the reference moments. Seeds cannot match across languages, so the TypeScript test compares means within combined MCSE and standard deviations within 10%.

## Limitations

- Pure Python speed: see above. Models with more than a few dozen parameters or a few hundred observations take minutes.
- No batching inside the autodiff: matmul is 2-D only, `Dirichlet`, `MultivariateNormal` and `LKJCholesky` take one parameter set (no batch dimension), and the simplex and correlation transforms work on one vector or matrix per site.
- `plate` broadcasts but does not subsample.
- Only a diagonal metric for NUTS and HMC; no dense metric.
- Discrete latent variables need `enumerate_posterior` (which requires every latent site discrete, a fixed site structure, and a small joint space) or a hand-written particle filter. There is no automatic marginalisation of discrete sites inside NUTS; the mixture example sums the assignments out by hand with `logsumexp`.
- The particle filter is a bootstrap filter over a user-supplied state-space model, not general SMC over arbitrary programs.
- `LKJCholesky.log_prob` omits the normalising constant (it does not matter unless the concentration is itself a parameter).
- On easy targets the realised NUTS acceptance statistic after warm-up sits above the 0.8 target (about 0.9 on the normal-normal model), as it does in Stan. The dual averaging is Stan's, and the warm-up iterations themselves average about 0.79; the averaged final step size is what lands higher (see docs/DESIGN.md). The test only checks that the realised value lands between 0.8 and 0.98 and moves with the target.
- Gamma draws with a very small shape underflow to 0 (for shape 0.001 about half of the true mass lies below the smallest double). Beta and Dirichlet draws with tiny concentrations are computed on the log scale and stay valid.
- ADVI uses a fixed number of steps with no convergence test.
- The page's NUTS is a port, so it is a second implementation to keep in step; it is tested only on three targets.

## Licence

MIT. See [LICENSE](LICENSE).
