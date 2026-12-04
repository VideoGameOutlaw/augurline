"""Augurline: a probabilistic programming system in pure Python."""

from . import diagnostics, distributions, special, transforms
from .distributions import (
    Bernoulli,
    Beta,
    Binomial,
    Categorical,
    Cauchy,
    Dirichlet,
    Exponential,
    Gamma,
    HalfNormal,
    LKJCholesky,
    LogNormal,
    MultivariateNormal,
    Normal,
    Poisson,
    StudentT,
)
from .handlers import (
    block,
    condition,
    deterministic,
    factor,
    observe,
    param,
    plate,
    replay,
    sample,
    scale,
    seed,
    substitute,
    trace,
)
from .infer.advi import ADVIResult, advi
from .infer.enum import EnumResult, enumerate_posterior
from .infer.hmc import HMC, NUTS
from .infer.mcmc import MCMC, Posterior, RandomWalk
from .infer.potential import Potential, model_trace
from .infer.smc import kalman_local_level, particle_filter
from .rng import Rng
from .sbc import run_sbc
from .tensor import Tensor, cholesky, concat, matmul, stack, tensor, value_and_grad

__version__ = "0.1.0"

__all__ = [
    "ADVIResult", "Bernoulli", "Beta", "Binomial", "Categorical", "Cauchy", "Dirichlet", "EnumResult", "Exponential",
    "Gamma", "HMC", "HalfNormal", "LKJCholesky", "LogNormal", "MCMC", "MultivariateNormal", "NUTS", "Normal",
    "Poisson", "Posterior", "Potential", "RandomWalk", "Rng", "StudentT", "Tensor", "advi", "block", "cholesky",
    "concat", "condition", "deterministic", "diagnostics", "distributions", "enumerate_posterior", "factor",
    "kalman_local_level", "matmul", "model_trace", "observe", "param", "particle_filter", "plate", "replay",
    "run_sbc", "sample", "scale", "seed", "special", "stack", "substitute", "tensor", "trace", "transforms",
    "value_and_grad",
]
