"""
Replicates Table 4.1 of Andrews (2012): GARCH(1,1), alpha0 = 0.01, alpha1 = 0.5,
beta1 = 0.4, so theta0 = (alpha1/alpha0, beta1) = (50, 0.4).
Noise: N(0,1) and rescaled t3. n = 250, 500, 2000. 1000 replications.
Weight: lambda_t7. Extension: Gaussian QMLE on the same series.
"""
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from rankgarch import J_tilde, asymptotic_cov, fit_qmle, fit_rank, lambda_t7, simulate_garch11

THETA0 = np.array([50.0, 0.4])
J = J_tilde(lambda_t7)
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 1000


def one_rep(args):
    noise, n, rep = args
    seed = 1_000_000 * (noise == "t3") + 10_000 * n + rep
    x = simulate_garch11(n, 0.01, 0.5, 0.4, noise, rng=seed)
    out = {"noise": noise, "n": n, "rep": rep}
    f = fit_rank(x, "t7", rng=seed + 7)
    c = asymptotic_cov(f, "t7", J=J)
    for i, name in enumerate(["theta1", "theta2"]):
        out[f"R_{name}"] = f["theta"][i]
        out[f"R_{name}_se"] = c["se"][i]
        out[f"R_{name}_cover"] = abs(f["theta"][i] - THETA0[i]) <= 1.96 * c["se"][i]
    try:
        q = fit_qmle(x)
        out["Q_theta1"], out["Q_theta2"] = q["theta"]
    except Exception:
        out["Q_theta1"] = out["Q_theta2"] = np.nan
    return out


if __name__ == "__main__":
    jobs = [(noise, n, r) for n in (250, 500, 2000) for noise in ("normal", "t3") for r in range(REPS)]
    t0 = time.time()
    with Pool(2) as pool:
        rows = []
        for i, row in enumerate(pool.imap_unordered(one_rep, jobs, chunksize=20)):
            rows.append(row)
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{len(jobs)} done, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows).sort_values(["n", "noise", "rep"])
    df.to_csv("../results/simulation_raw.csv", index=False)
    print("finished in", round(time.time() - t0), "s")
