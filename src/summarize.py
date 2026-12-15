"""Compare our simulation with Table 4.1 of Andrews (2012) and with Gaussian QMLE."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("../results/simulation_raw.csv")
THETA0 = {"theta1": 50.0, "theta2": 0.4}

# Table 4.1 from the paper (lambda_t7): (emp. mean, emp. SD, % coverage), by (n, noise, param)
PAPER = {
    (250, "normal", "theta1"): (48.3, 20.2, 85.4), (250, "t3", "theta1"): (52.0, 28.6, 89.0),
    (250, "normal", "theta2"): (0.378, 0.124, 92.6), (250, "t3", "theta2"): (0.369, 0.178, 91.0),
    (500, "normal", "theta1"): (50.3, 14.4, 91.7), (500, "t3", "theta1"): (49.8, 17.8, 91.0),
    (500, "normal", "theta2"): (0.389, 0.079, 94.8), (500, "t3", "theta2"): (0.385, 0.122, 95.1),
    (2000, "normal", "theta1"): (49.8, 7.00, 94.1), (2000, "t3", "theta1"): (50.4, 8.83, 95.6),
    (2000, "normal", "theta2"): (0.398, 0.038, 96.6), (2000, "t3", "theta2"): (0.399, 0.057, 97.6),
}

rows = []
for (n, noise), g in df.groupby(["n", "noise"]):
    for p in ("theta1", "theta2"):
        pm, psd, pcov = PAPER[(n, noise, p)]
        r, q = g[f"R_{p}"], g[f"Q_{p}"].dropna()
        rows.append({
            "n": n, "noise": noise, "param": p,
            "paper_mean": pm, "our_mean": r.mean(),
            "paper_sd": psd, "our_sd": r.std(),
            "paper_cover%": pcov, "our_cover%": 100 * g[f"R_{p}_cover"].mean(),
            "rank_rmse": np.sqrt(np.mean((r - THETA0[p]) ** 2)),
            "qmle_rmse": np.sqrt(np.mean((q - THETA0[p]) ** 2)),
            "rank_mad": np.median(np.abs(r - THETA0[p])),
            "qmle_mad": np.median(np.abs(q - THETA0[p])),
            "qmle_failed": g[f"Q_{p}"].isna().sum(),
        })
tab = pd.DataFrame(rows)
tab.to_csv("../results/table41_comparison.csv", index=False)
with pd.option_context("display.width", 200, "display.precision", 3):
    print(tab.to_string(index=False))

# Figure 1: sampling distributions, rank vs QMLE, n = 2000
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for i, noise in enumerate(("normal", "t3")):
    g = df[(df.n == 2000) & (df.noise == noise)]
    for j, p in enumerate(("theta1", "theta2")):
        ax = axes[i, j]
        lo, hi = np.percentile(pd.concat([g[f"R_{p}"], g[f"Q_{p}"]]).dropna(), [0.5, 99.5])
        bins = np.linspace(lo, hi, 50)
        ax.hist(g[f"R_{p}"], bins=bins, alpha=0.6, label="Rank (λ_t7)", color="#2a6f97")
        ax.hist(g[f"Q_{p}"].dropna(), bins=bins, alpha=0.5, label="Gaussian QMLE", color="#e07a5f")
        ax.axvline(THETA0[p], color="k", lw=1)
        label = "θ₁ = α₁/α₀" if p == "theta1" else "θ₂ = β₁"
        ax.set_title(f"{label}, {'N(0,1)' if noise == 'normal' else 'rescaled t₃'} noise, n = 2000")
        if i == 0 and j == 0:
            ax.legend()
fig.tight_layout()
fig.savefig("../figures/fig1_rank_vs_qmle_n2000.png", dpi=150)

# Figure 2: our empirical SD vs paper, by n
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for j, p in enumerate(("theta1", "theta2")):
    ax = axes[j]
    for noise, c in (("normal", "#2a6f97"), ("t3", "#e07a5f")):
        t = tab[(tab.param == p) & (tab.noise == noise)]
        ax.plot(t.n, t.paper_sd, "o--", color=c, label=f"paper, {noise}")
        ax.plot(t.n, t.our_sd, "s-", color=c, label=f"ours, {noise}")
    ax.set_xscale("log"); ax.minorticks_off()
    ax.set_xticks([250, 500, 2000]); ax.set_xticklabels([250, 500, 2000])
    ax.set_xlabel("n"); ax.set_ylabel("empirical SD")
    ax.set_title("θ₁" if p == "theta1" else "θ₂")
    if j == 0:
        ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("../figures/fig2_sd_vs_paper.png", dpi=150)
