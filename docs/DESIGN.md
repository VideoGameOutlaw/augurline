# Design notes

This file collects the mathematics behind each part of Augurline and the choices made where the literature offers more than one.

## 1. Automatic differentiation

A tensor is a flat row-major list with a shape. For an operation y = f(x_1, ..., x_k) the node stores a closure that maps the upstream gradient ḡ = ∂L/∂y to ∂L/∂x_i. `backward()` does one iterative depth-first search for a topological order and then runs the closures from the output back, adding contributions when a node feeds several consumers.

Broadcasting follows NumPy: shapes are aligned on the right and each dimension is either equal or 1. The forward pass expands each operand with a cached index map from output positions to operand positions; the backward pass uses the same map to sum the gradient back into the operand's shape.

Vector-Jacobian products that are not elementwise:

- matmul C = AB: ∂L/∂A = Ḡ Bᵀ, ∂L/∂B = Aᵀ Ḡ.
- logsumexp along an axis: ∂/∂x_i = softmax(x)_i.
- triangular solve z = L⁻¹ b: b̄ = L⁻ᵀ z̄ and L̄ = −tril(b̄ zᵀ).
- gather (indexing, transposes, slicing, building a triangular matrix from a vector): a scatter-add of the gradient.

## 2. Special functions

**Log-gamma.** Lanczos with g = 7 and nine coefficients for x ≥ 0.5,

  log Γ(x+1) = ½ log 2π + (x + ½) log t − t + log A_g(x),  t = x + g + ½,

with the reflection Γ(x)Γ(1−x) = π / sin πx below 0.5 (sin πx evaluated as sin π(x − round x), which is exact near the poles) and Stirling's series above 10⁷. The test bounds the relative error against `math.lgamma` by 10⁻¹³. The Student-t normaliser needs log Γ(x + ½) − log Γ(x), which cancels badly for large x, so above x = 1000 it uses ½ log x − 1/(8x) + 1/(192x³).

**Digamma.** The recurrence ψ(x) = ψ(x+1) − 1/x moves the argument above 10, then

  ψ(x) ≈ log x − 1/(2x) − Σ_{k=1}^{7} B_{2k} / (2k x^{2k}),

with reflection ψ(1−x) − ψ(x) = π cot πx for negative arguments. Accurate to about 10⁻¹⁵ near 1.

**Inverse normal CDF.** Acklam's rational approximation and one Halley step. **Upper incomplete gamma** (for chi-square p-values): the series for x < a + 1, Lentz's continued fraction otherwise.

## 3. Random variates

- Normal: Marsaglia's polar method.
- Gamma(a), a ≥ 1: Marsaglia and Tsang (2000): d = a − 1/3, c = 1/√(9d), propose v = (1 + cZ)³, accept if U < 1 − 0.0331 Z⁴ or log U < Z²/2 + d(1 − v + log v). For a < 1: Gamma(a) = Gamma(a+1) · U^{1/a}. For tiny a most of the mass lies below the smallest double (about half of it for a = 0.001), so such draws round to 0.
- Beta and Dirichlet from normalised gammas; when a concentration is below 1 the gammas are drawn and normalised on the log scale, so tiny concentrations give points near the corners instead of 0/0. Student-t as Z / √(χ²_ν/ν).
- Poisson: Knuth's product of uniforms for λ < 10, Hörmann's transformed rejection (PTRS) above.
- LKJ: the vine method. The canonical partial correlation at level j (conditioning on j variables) is 2·Beta(b, b) − 1 with b = η + (K − 2 − j)/2; row i of the Cholesky factor is built as L_ij = z_ij √(1 − Σ_{k<j} L_ik²).

## 4. Transforms and Jacobians

If x = T(u) and the model density is p(x), the sampler targets p(T(u)) |det ∂T/∂u|.

| support | T(u) | log |det J| |
|---|---|---|
| positive (lower bound a) | a + eᵘ | Σ u |
| interval (a, b) | a + (b − a) σ(u) | Σ log(b − a) + log σ(u) + log σ(−u) |
| simplex (K) | stick-breaking, below | Σ_k log z_k + log(1 − z_k) + log r_k |
| Cholesky of a correlation matrix | canonical partial correlations z = tanh(u) | Σ log(1 − z²) + Σ_{i>j} ½ log(1 − Σ_{k<j} L_ik²) |

Stick-breaking (Stan): for k = 1..K−1, z_k = σ(u_k − log(K − k)), x_k = r_k z_k with r_k = 1 − Σ_{j<k} x_j, and x_K = r_K. The offset makes u = 0 map to the uniform simplex. The free coordinates are x_1..x_{K−1}, and the Jacobian is triangular, so its determinant is the product of the diagonal ∂x_k/∂u_k = r_k z_k (1 − z_k).

Every log-Jacobian is tested against log |det| of a central-difference Jacobian.

## 5. NUTS

The implementation follows Stan's `base_nuts` (Betancourt 2017, appendix A) with multinomial sampling.

Hamiltonian H(q, p) = −log π(q) + ½ pᵀ M⁻¹ p, with diagonal M⁻¹. Leapfrog:

  p ← p + (ε/2) ∇log π(q);  q ← q + ε M⁻¹ p;  p ← p + (ε/2) ∇log π(q).

A transition draws p ~ N(0, M) and repeatedly doubles the trajectory in a random direction. A subtree of depth 0 is one leapfrog step with weight w = exp(H₀ − H); larger subtrees are two halves built in sequence. Within a subtree the proposal is the second half's with probability w₂ / (w₁ + w₂) (uniform multinomial sampling); at the top level the new subtree's proposal replaces the current sample with probability min(1, w_new / w_old) (biased progressive sampling, which favours moving further).

Termination uses the generalised no-U-turn criterion: with ρ the sum of momenta over a (sub)tree and p♯ = M⁻¹ p at its ends, continue only while p♯₋ · ρ > 0 and p♯₊ · ρ > 0. It is checked for every subtree, for every merged tree, and across each pair of adjacent halves extended by one point: for halves A (first) and B, p♯ at A's start and at B's start against ρ_A + p_{B,start}, and p♯ at A's end and B's end against ρ_B + p_{A,end}. These are exactly the additional checks in Stan's `base_nuts` (2020), at the top level and inside `build_tree`. A test starts from exact draws of a correlated Gaussian, applies one transition with a mismatched metric, and checks that the output is still distributed as the target. A step whose energy error exceeds 1000 is a divergence and ends the transition.

The acceptance statistic reported and fed to adaptation is the mean of min(1, w) over all leapfrog steps of the transition.

**Warm-up.** Iterations 0–74 adapt only the step size. Then windows of 25, 50, 100, … iterations collect draws; at the end of each window the inverse metric becomes the regularised variance (n/(n+5)) s² + 10⁻³ · 5/(n+5), the step size is re-initialised by Stan's doubling heuristic, and dual averaging restarts with μ = log(10ε). A window that would leave less than twice its size before the terminal buffer is stretched to the buffer. The last 50 iterations adapt the step size only. Dual averaging (Hoffman and Gelman 2014):

  s̄_t = (1 − 1/(t + t₀)) s̄_{t−1} + (δ − a_t)/(t + t₀),  x_t = μ − √t s̄_t / γ,  x̄_t = t^{−κ} x_t + (1 − t^{−κ}) x̄_{t−1},

with δ = 0.8, γ = 0.05, t₀ = 10, κ = 0.75; sampling uses ε = exp(x̄). This is Stan's `stepsize_adaptation` term for term. The warm-up iterations do average close to δ (0.79 on the normal-normal model), but the acceptance statistic falls steeply above the right step size, so the jittering warm-up step sizes average to δ while the single averaged ε that follows gives more (about 0.9 on easy targets). Stan shows the same overshoot.

## 6. ADVI

q(u) = N(μ, LLᵀ) with L = diag(e^ω) for mean-field, or lower triangular with positive diagonal e^ω for full-rank. ELBO(μ, ω, L) = E_ε[log p(x(μ + Lε), y) + log |det J|] + Σ ω + const, estimated with 4 draws of ε and differentiated by autodiff. For a Gaussian target N(m, Λ⁻¹) the mean-field optimum has means m and variances 1/Λ_ii; the full-rank optimum is exact. Both facts are tests.

## 7. Particle filter

Bootstrap proposals x_t ~ f(x_t | x_{t−1}), weights w_t ∝ w_{t−1} g(y_t | x_t), and

  log p̂(y_t | y_{1:t−1}) = log Σ_i w_{t−1}^i g(y_t | x_t^i) − log Σ_i w_{t−1}^i.

Systematic resampling (one uniform, N evenly spaced pointers) when ESS = 1 / Σ w̄² < N/2. The estimate of p(y_{1:T}) is unbiased; its log is biased low. The test averages p̂ / p over 20 seeds and compares the filtered means with the Kalman filter.

## 8. Enumeration

All discrete latent sites are found from one prior trace. Every element of every site is enumerated over its support, the model is re-run with `substitute` for each joint value, and log weights are normalised with logsumexp. The cost is the product of the support sizes, so this is an oracle for small models only.

## 9. Diagnostics

From Vehtari, Gelman, Simpson, Carpenter and Bürkner (2021):

- Split R-hat: halve every chain; with W the mean within-chain variance and B/n the variance of chain means, R̂ = √(((n−1)/n · W + B/n) / W).
- Rank normalisation: pooled ranks r (ties averaged), z = Φ⁻¹((r − 3/8)/(S + 1/4)). Chains are split first and then ranked, as in ArviZ and posterior, so the middle draw of an odd-length chain is left out of the ranks. Bulk R-hat is split R-hat of z; tail R-hat uses the folded draws |x − median| (median over all draws); reported R-hat is the larger. A test transcribes ArviZ's definitions independently and requires agreement to 1e-9.
- Degenerate input: constant draws, fewer than four draws per chain, or non-finite values give nan for R-hat and ESS, as in posterior; chains each stuck at a different value give R-hat = inf.
- ESS: ρ̂_t = 1 − (W − mean of chain autocovariances at lag t) / var⁺, summed in pairs until a pair is negative (Geyer's initial positive sequence), made monotone, then τ̂ = −1 + 2 Σ ρ̂_t (plus the last even term), ESS = mn/τ̂. Bulk ESS is ESS of split rank-normalised draws; tail ESS is the smaller ESS of the indicators I(x ≤ q₀.₀₅) and I(x ≤ q₀.₉₅).
- MCSE of the mean: sd / √ESS_mean. MCSE of the variance: sd of (x − x̄)² over √ESS of those squared deviations.
- E-BFMI: Σ (E_n − E_{n−1})² / Σ (E_n − Ē)², per chain.

## 10. Simulation-based calibration

Talts et al. (2018): for each replicate draw θ̃ ~ p(θ), ỹ ~ p(y | θ̃), then L posterior draws θ_1..θ_L given ỹ; the rank #{θ_l < θ̃} is uniform on {0, ..., L} exactly when the posterior draws are correct. Ranks are binned into B bins with L + 1 divisible by B, and Pearson's chi-square with B − 1 degrees of freedom tests uniformity. Draws are thinned to reduce autocorrelation, which would otherwise make a correct sampler's histogram look non-uniform.

## References

- Betancourt, M. (2017). A conceptual introduction to Hamiltonian Monte Carlo. arXiv:1701.02434.
- Hoffman, M. D. and Gelman, A. (2014). The No-U-Turn sampler. JMLR 15.
- Hörmann, W. (1993). The transformed rejection method for generating Poisson random variables.
- Kucukelbir, A. et al. (2017). Automatic differentiation variational inference. JMLR 18.
- Lewandowski, D., Kurowicka, D. and Joe, H. (2009). Generating random correlation matrices based on vines and extended onion method.
- Marsaglia, G. and Tsang, W. W. (2000). A simple method for generating gamma variables.
- Talts, S. et al. (2018). Validating Bayesian inference algorithms with simulation-based calibration. arXiv:1804.06788.
- Vehtari, A. et al. (2021). Rank-normalization, folding, and localization: an improved R-hat. Bayesian Analysis 16.
