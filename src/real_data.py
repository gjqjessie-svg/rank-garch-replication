"""
Real-data application. The paper fits daily JPY/USD log-returns (1993-2002).
That series is not bundled offline, so we use daily S&P 500 log-returns
(1999-2018, bundled with the `arch` package) and follow the same steps:
rank estimate with lambda_t7, 95% CIs, alpha0 via Remark 9, compare with
Gaussian QMLE and Student-t MLE, then residual diagnostics.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arch import arch_model
from arch.data import sp500
from scipy import stats
from statsmodels.tsa.stattools import acf

from rankgarch import asymptotic_cov, fit_rank, sigma_tilde2

px = sp500.load()["Adj Close"]
r = np.log(px).diff().dropna()
x = r.values.copy()
print(f"S&P 500 daily log-returns: {r.index[0].date()} to {r.index[-1].date()}, n = {len(x)}, "
      f"zero returns = {(x == 0).sum()}")

fit = fit_rank(x, "t7", rng=2012)
cov = asymptotic_cov(fit, "t7")
th, se = fit["theta"], cov["se"]
rows = [{
    "method": "Rank (lambda_t7)", "alpha0": fit["alpha0"], "alpha1": fit["alpha1"], "beta1": fit["beta1"],
    "theta1": th[0], "theta1_lo": th[0] - 1.96 * se[0], "theta1_hi": th[0] + 1.96 * se[0],
    "beta1_lo": th[1] - 1.96 * se[1], "beta1_hi": th[1] + 1.96 * se[1],
}]
for dist, name in (("normal", "Gaussian QMLE"), ("t", "Student-t MLE")):
    res = arch_model(x, mean="Zero", vol="GARCH", p=1, q=1, dist=dist, rescale=False).fit(disp="off")
    p = res.params
    row = {"method": name, "alpha0": p["omega"], "alpha1": p["alpha[1]"], "beta1": p["beta[1]"],
           "theta1": p["alpha[1]"] / p["omega"]}
    if dist == "t":
        row["nu"] = p["nu"]
    rows.append(row)
    if dist == "normal":
        qmle_vol = res.conditional_volatility
est = pd.DataFrame(rows)
est.to_csv("../results/sp500_estimates.csv", index=False)
with pd.option_context("display.width", 200, "display.float_format", "{:.6g}".format):
    print(est.to_string(index=False))

# standardized residuals from the rank fit
s2 = fit["alpha0"] * sigma_tilde2(th, fit["dispersion"].x2)
z = x / np.sqrt(s2)
# The paper's initialization sigma~_1^2 = 1 makes the first few fitted variances
# far too small (z_1 is about 14), so drop a 50-day warm-up before diagnostics.
WARM = 50
z = z[WARM:]
print(f"(dropped first {WARM} days as warm-up for the sigma~ recursion)")
res_q = arch_model(x, mean="Zero", vol="GARCH", p=1, q=1, rescale=False).fit(disp="off")
print(f"excess kurtosis of standardized residuals: rank = {stats.kurtosis(z):.2f}, "
      f"QMLE = {stats.kurtosis((x / res_q.conditional_volatility)[WARM:]):.2f}")
print(f"persistence alpha1 + beta1: rank = {fit['alpha1'] + fit['beta1']:.4f}, "
      f"QMLE = {res_q.params['alpha[1]'] + res_q.params['beta[1]']:.4f}")
nu, loc, scale = stats.t.fit(z, floc=0)
print(f"fitted t df for standardized residuals = {nu:.2f}")
print("Ljung-Box-style check, ACF of z^2 at lags 1-5:", np.round(acf(z**2, nlags=5)[1:], 3))
print("ACF of x^2 at lags 1-5 (before):", np.round(acf(x**2, nlags=5)[1:], 3))

fig, axes = plt.subplots(2, 2, figsize=(11, 7))
ax = axes[0, 0]
ax.plot(r.index[WARM:], np.sqrt(s2[WARM:]) * np.sqrt(252), lw=0.7, label="Rank estimate", color="#2a6f97")
ax.plot(r.index[WARM:], qmle_vol[WARM:] * np.sqrt(252), lw=0.7, alpha=0.7, label="Gaussian QMLE", color="#e07a5f")
ax.set_title("Fitted conditional volatility (annualized)"); ax.legend()
ax = axes[0, 1]
stats.probplot(z, dist="norm", plot=ax); ax.set_title("QQ plot of standardized residuals vs normal")
ax = axes[1, 0]
lags = np.arange(1, 31)
ax.bar(lags - 0.2, acf(x**2, nlags=30)[1:], width=0.4, label="returns²", color="#999")
ax.bar(lags + 0.2, acf(z**2, nlags=30)[1:], width=0.4, label="standardized residuals²", color="#2a6f97")
ax.axhline(1.96 / np.sqrt(len(z)), ls="--", c="k", lw=0.7); ax.axhline(-1.96 / np.sqrt(len(z)), ls="--", c="k", lw=0.7)
ax.set_title("ACF of squares: volatility clustering removed?"); ax.legend()
ax = axes[1, 1]
grid = np.linspace(-6, 6, 400)
ax.hist(z, bins=80, density=True, alpha=0.5, color="#2a6f97")
ax.plot(grid, stats.norm.pdf(grid), label="N(0,1)", color="k")
ax.plot(grid, stats.t.pdf(grid, nu, scale=scale), label=f"t, df = {nu:.1f}", color="#e07a5f")
ax.set_xlim(-6, 6); ax.set_title("Standardized residuals"); ax.legend()
fig.tight_layout()
fig.savefig("../figures/fig3_sp500_application.png", dpi=150)
