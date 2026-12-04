"""Random variate generation on top of one ``random.Random`` (Mersenne Twister).

The uniform stream is bit-identical on every platform for a given seed.
Normal, gamma and other variates pass uniforms through ``math.log``,
``math.sqrt`` and friends; ``sqrt`` is correctly rounded everywhere, but
``log``/``exp``/``sin`` come from the platform libm and can differ in the last
unit in the last place. The variate generators never branch on a value that
has passed through libm except in accept/reject tests, so in practice the
draws agree to the last few ulps across platforms.
"""

from __future__ import annotations

import math
import random


class Rng:
    """A seeded source of random variates. One per chain, never shared."""

    def __init__(self, seed: int | str | None = 0) -> None:
        self._r = random.Random(f"augurline:{seed}" if isinstance(seed, int) else seed)
        self._spare: float | None = None

    @classmethod
    def for_chain(cls, seed: int, chain: int) -> Rng:
        return cls(f"augurline:{seed}:chain{chain}")

    def uniform(self) -> float:
        """A double in [0, 1) with 53 random bits."""
        return self._r.random()

    def uniform_open(self) -> float:
        """A double in (0, 1)."""
        while True:
            u = self._r.random()
            if u > 0.0:
                return u

    def randbelow(self, n: int) -> int:
        return self._r.randrange(n)

    def normal(self) -> float:
        """Standard normal by the Marsaglia polar method."""
        if self._spare is not None:
            z, self._spare = self._spare, None
            return z
        while True:
            u = 2.0 * self._r.random() - 1.0
            v = 2.0 * self._r.random() - 1.0
            s = u * u + v * v
            if 0.0 < s < 1.0:
                break
        f = math.sqrt(-2.0 * math.log(s) / s)
        self._spare = v * f
        return u * f

    def exponential(self) -> float:
        return -math.log(self.uniform_open())

    def gamma(self, shape: float) -> float:
        """Gamma(shape, 1) by Marsaglia and Tsang (2000); shape < 1 uses the boost U^(1/shape)."""
        if shape <= 0.0:
            raise ValueError("gamma shape must be positive")
        if shape < 1.0:
            boost = self.uniform_open() ** (1.0 / shape)
            return self.gamma(shape + 1.0) * boost
        d = shape - 1.0 / 3.0
        c = 1.0 / math.sqrt(9.0 * d)
        while True:
            x = self.normal()
            v = 1.0 + c * x
            if v <= 0.0:
                continue
            v = v * v * v
            u = self.uniform_open()
            x2 = x * x
            if u < 1.0 - 0.0331 * x2 * x2:
                return d * v
            if math.log(u) < 0.5 * x2 + d * (1.0 - v + math.log(v)):
                return d * v

    def log_gamma(self, shape: float) -> float:
        """log of a Gamma(shape, 1) draw. For shape < 1 the boost is applied on the log scale,
        so tiny shapes (where the draw itself underflows to 0) still give a finite value."""
        if shape < 1.0:
            log_boost = math.log(self.uniform_open()) / shape  # same draw order as gamma()
            return math.log(self.gamma(shape + 1.0)) + log_boost
        return math.log(self.gamma(shape))

    def beta(self, a: float, b: float) -> float:
        if a >= 1.0 and b >= 1.0:
            x = self.gamma(a)
            y = self.gamma(b)
            return x / (x + y)
        lx = self.log_gamma(a)
        ly = self.log_gamma(b)
        # x / (x + y) = sigmoid(lx - ly), without 0 / 0 when both gammas underflow.
        d = lx - ly
        return 1.0 / (1.0 + math.exp(-d)) if d >= 0.0 else math.exp(d) / (1.0 + math.exp(d))

    def dirichlet(self, alpha: list[float]) -> list[float]:
        if min(alpha) >= 1.0:
            g = [self.gamma(a) for a in alpha]
            s = math.fsum(g)
            return [v / s for v in g]
        lg = [self.log_gamma(a) for a in alpha]
        m = max(lg)
        w = [math.exp(v - m) for v in lg]
        s = math.fsum(w)
        return [v / s for v in w]

    def poisson(self, lam: float) -> int:
        """Knuth's product method below 10, Hormann's PTRS transformed rejection above."""
        if lam < 0.0:
            raise ValueError("poisson rate must be non-negative")
        if lam == 0.0:
            return 0
        if lam < 10.0:
            limit = math.exp(-lam)
            k, prod = 0, self.uniform_open()
            while prod > limit:
                k += 1
                prod *= self.uniform_open()
            return k
        slam = math.sqrt(lam)
        loglam = math.log(lam)
        b = 0.931 + 2.53 * slam
        a = -0.059 + 0.02483 * b
        inv_alpha = 1.1239 + 1.1328 / (b - 3.4)
        vr = 0.9277 - 3.6224 / (b - 2.0)
        while True:
            u = self.uniform() - 0.5
            v = self.uniform_open()
            us = 0.5 - abs(u)
            k = math.floor((2.0 * a / us + b) * u + lam + 0.43)
            if us >= 0.07 and v <= vr:
                return int(k)
            if k < 0 or (us < 0.013 and v > us):
                continue
            from .special import lgamma

            if math.log(v * inv_alpha / (a / (us * us) + b)) <= -lam + k * loglam - lgamma(k + 1.0):
                return int(k)

    def binomial(self, n: int, p: float) -> int:
        """Exact, by counting n Bernoulli trials (O(n); fine for the small n used here)."""
        return sum(1 for _ in range(n) if self._r.random() < p)

    def categorical(self, probs: list[float]) -> int:
        u = self._r.random() * math.fsum(probs)
        acc = 0.0
        for i, p in enumerate(probs):
            acc += p
            if u < acc:
                return i
        return len(probs) - 1
