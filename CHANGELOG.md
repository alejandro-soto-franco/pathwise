# Changelog

Changes to pathwise by release.

---

## [0.2.0] - 2026-03-25

### Added

- **SRI scheme** (`pathwise::sri()`): strong-order 1.5 Stochastic Runge–Kutta (Kloeden–Platen Taylor 1.5) for scalar SDEs. Its strong error is lower than Milstein at the same step count for smooth diffusion coefficients.
- **CIR process** (`pathwise::cir(kappa, theta, sigma)`): Cox–Ingersoll–Ross mean-reverting positive process. Requires the strict Feller condition `2*kappa*theta > sigma^2` and raises `ValueError` otherwise. Full truncation keeps paths non-negative.
- **Heston stochastic volatility** (`pathwise::heston(mu, kappa, theta, xi, rho)`): correlated log-price/variance system. Returns `(n_paths, n_steps+1, 2)` array where `[:, :, 0]` is log-price and `[:, :, 1]` is variance.
- **Correlated OU** (`pathwise::corr_ou(theta, mu, sigma_flat)`): N-dimensional Ornstein–Uhlenbeck with full covariance matrix. Python bindings support N=2. Higher dimensions use the Rust API (`pathwise_core::corr_ou`).
- **`pathwise-geo` crate**: SDE simulation on Riemannian manifolds using [cartan](https://github.com/alejandro-soto-franco/cartan). Contains the `GeodesicEuler`, `GeodesicMilstein` and `GeodesicSRI` schemes and `manifold_simulate` for SDEs on S^n, SO(n) and SPD(n). Python bindings are planned for v0.3.
- **`simulate_nd`**: multi-dimensional simulation returning `Array3<f64>` of shape `(n_paths, n_steps+1, N)`.
- **`MilsteinNd`**: diagonal Levy area correction for nD SDEs.
- **`Increment<B>` / `NoiseIncrement` / `State` traits**: the base of the unified scheme API. `Increment` has both `dW` and `dZ` (the Levy area). SRI therefore needs no resampling.
- Error variants: `FellerViolation`, `DimensionMismatch`.

### Changed

- `Scheme<S>` trait redesigned: `step` takes `&Increment<Self::Noise>` in place of a bare `dw: f64`. Higher-order schemes need the extra noise terms.
- `EulerMaruyama` is generic over both `f64` and `SVector<f64, N>` state types.
- `simulate` returns `PyObject` in the Python layer, since the output is 2D for scalar SDEs and 3D for nD SDEs.

---

## [0.1.0] - 2026-03-01

Initial release.

- `pathwise-core`: `EulerMaruyama`, `Milstein` schemes; `bm`, `gbm`, `ou` processes; `simulate` returning `Array2<f64>`.
- `pathwise-py`: Python bindings via PyO3; `euler()`, `milstein()`, `bm()`, `gbm()`, `ou()`, `sde()`, `simulate()`.
- Parallel CPU simulation via Rayon for built-in processes; GIL-bound serial path for custom Python callables.
- Statistical tests for convergence orders, BM/GBM/OU moments and Black–Scholes pricing.
