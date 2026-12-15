"""
Rank-based (R-) estimation for GARCH(1,1), replicating Andrews (2012),
"Rank-Based Estimation for GARCH Processes", Econometric Theory 28(5), 1037-1064.

The estimator targets the scale-transformed parameters
    theta = (alpha1 / alpha0, beta1)
because the location of ln(X_t^2) absorbs alpha0. alpha0 is recovered afterwards
(Remark 9 of the paper).
"""
import ctypes
import os

import numpy as np
from scipy import integrate, optimize, stats

_lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libdispersion.so"))
_dptr = ctypes.POINTER(ctypes.c_double)
_lib.dispersion.restype = ctypes.c_double
_lib.dispersion.argtypes = [ctypes.c_double, ctypes.c_double, _dptr, _dptr,
                            ctypes.c_int, _dptr, _dptr]


# ---------------------------------------------------------------- weight functions
def lambda_t7(x):
    """Optimal weight for rescaled t7 noise:
    lambda(x) = (7 q^2 - 5) / (q^2 + 5), q = F^{-1}_{t7,rescaled}((x + 1) / 2)."""
    q = stats.t.ppf((np.asarray(x) + 1) / 2, df=7) * np.sqrt(5 / 7)
    with np.errstate(invalid="ignore"):
        out = (7 * q**2 - 5) / (q**2 + 5)
    return np.where(np.isinf(q), 7.0, out)               # lambda(1) = 7 (limit)


def lambda_wilcoxon(x):
    return 2 * np.asarray(x) - 1


WEIGHTS = {"t7": lambda_t7, "wilcoxon": lambda_wilcoxon}


def J_tilde(lam):
    """J~ = int_0^1 lambda^2 - (int_0^1 lambda)^2."""
    m1 = integrate.quad(lambda x: float(lam(x)), 0, 1, limit=200)[0]
    m2 = integrate.quad(lambda x: float(lam(x)) ** 2, 0, 1, limit=200)[0]
    return m2 - m1**2


# ---------------------------------------------------------------- core recursion
def sigma_tilde2(theta, x2):
    """sigma~_t^2 with sigma~_1^2 = 1 (paper's initialization). Length n."""
    from scipy.signal import lfilter
    t1, t2 = theta
    u = np.empty_like(x2)
    u[0] = 1.0
    u[1:] = 1.0 + t1 * x2[:-1]
    # s_t = u_t + t2 * s_{t-1}, with s_1 = 1  (u[0] = 1 and s_0 = 0)
    return lfilter([1.0], [1.0, -t2], u)


def residuals(theta, x2):
    """eps_t = ln X_t^2 - ln sigma~_t^2, t = 2..n."""
    s2 = sigma_tilde2(theta, x2)
    return np.log(x2[1:]) - np.log(s2[1:])


class Dispersion:
    """Callable D(theta) backed by the C implementation."""

    def __init__(self, x, weight="t7"):
        x = np.asarray(x, dtype=float).copy()
        x[x == 0] = 1e-8  # paper replaces zero returns with 1e-8
        self.x2 = np.ascontiguousarray(x**2)
        self.logx2 = np.ascontiguousarray(np.log(self.x2))
        self.n = len(x)
        N = self.n - 1
        self.lam_fn = WEIGHTS[weight]
        self.lam = np.ascontiguousarray(self.lam_fn(np.arange(1, N + 1) / (N + 1)))
        self.work = np.empty(N)
        self._p = [a.ctypes.data_as(_dptr) for a in (self.x2, self.logx2, self.lam, self.work)]

    def __call__(self, theta):
        t1, t2 = theta
        if t1 < 0 or t2 < 0 or t2 >= 1:
            return 1e10
        p = self._p
        return _lib.dispersion(t1, t2, p[0], p[1], self.n, p[2], p[3])


# ---------------------------------------------------------------- estimation
def fit_rank(x, weight="t7", n_starts=100, n_keep=3, rng=None):
    """Random starts (paper: 100), keep the best 3, polish each with Nelder-Mead."""
    rng = np.random.default_rng(rng)
    D = Dispersion(x, weight)
    v = np.var(x)
    starts = []
    for _ in range(n_starts):
        a1, b1 = rng.dirichlet([1, 1, 1])[:2]          # a1 + b1 < 1
        a0 = v * (1 - a1 - b1)
        starts.append((a1 / a0, b1))
    starts.sort(key=D)
    best = None
    for s in starts[:n_keep]:
        r = optimize.minimize(D, s, method="Nelder-Mead",
                              options={"xatol": 1e-7, "fatol": 1e-10, "maxiter": 4000,
                                       "maxfev": 8000, "adaptive": True})
        if best is None or r.fun < best.fun:
            best = r
    theta = best.x
    eps = residuals(theta, D.x2)
    alpha0 = np.mean(np.exp(eps))                       # Remark 9
    return {"theta": theta, "alpha0": alpha0, "alpha1": alpha0 * theta[0],
            "beta1": theta[1], "D": best.fun, "eps": eps, "dispersion": D}


def asymptotic_cov(fit, weight="t7", J=None):
    """Sigma_hat = J~ K_hat^{-2} Gamma_hat^{-1} (Theorem 3.1 / Section 3)."""
    lam = WEIGHTS[weight]
    J = J_tilde(lam) if J is None else J
    D = fit["dispersion"]
    theta = fit["theta"]
    x2 = D.x2
    n = D.n
    t1, t2 = theta
    # derivatives of sigma~^2 w.r.t. theta (zero at t = 1)
    s2 = sigma_tilde2(theta, x2)
    from scipy.signal import lfilter
    g1 = np.zeros(n); g2 = np.zeros(n)
    u1 = np.zeros(n); u1[1:] = x2[:-1]
    u2 = np.zeros(n); u2[1:] = s2[:-1]
    g1 = lfilter([1.0], [1.0, -t2], u1)
    g2 = lfilter([1.0], [1.0, -t2], u2)
    deps = -np.column_stack([g1[1:], g2[1:]]) / s2[1:, None]
    dc = deps - deps.mean(axis=0)
    Gamma = dc.T @ dc / n
    # K_hat with Gaussian kernel density of residuals
    eps = np.sort(fit["eps"])
    N = len(eps)
    iqr = np.subtract(*np.percentile(eps, [75, 25]))
    b = 0.9 * N ** (-0.2) * min(np.std(eps, ddof=1), iqr / 1.34)
    fhat = stats.gaussian_kde(eps, bw_method=b / np.std(eps, ddof=1))(eps)
    grid = np.arange(0, N + 1) / N
    dlam = np.diff(lam(grid))
    K = np.sum(fhat * dlam)
    Sigma = J / K**2 * np.linalg.inv(Gamma)
    se = np.sqrt(np.diag(Sigma) / n)
    return {"Sigma": Sigma, "se": se, "J": J, "K": K, "Gamma": Gamma}


# ---------------------------------------------------------------- simulation helpers
def simulate_garch11(n, alpha0, alpha1, beta1, noise="normal", burn=500, rng=None):
    rng = np.random.default_rng(rng)
    m = n + burn
    if noise == "normal":
        z = rng.standard_normal(m)
    elif noise == "t3":
        z = rng.standard_t(3, m) / np.sqrt(3.0)        # rescaled to unit variance
    else:
        raise ValueError(noise)
    x = np.empty(m)
    s2 = alpha0 / (1 - alpha1 - beta1)
    for t in range(m):
        x[t] = np.sqrt(s2) * z[t]
        s2 = alpha0 + alpha1 * x[t] ** 2 + beta1 * s2
    return x[burn:]


def fit_qmle(x):
    """Gaussian QMLE via the `arch` package; returns theta on the paper's scale."""
    from arch import arch_model
    res = arch_model(x, mean="Zero", vol="GARCH", p=1, q=1, dist="normal",
                     rescale=False).fit(disp="off", show_warning=False)
    w, a, b = res.params["omega"], res.params["alpha[1]"], res.params["beta[1]"]
    return {"theta": np.array([a / w, b]), "alpha0": w, "alpha1": a, "beta1": b}
