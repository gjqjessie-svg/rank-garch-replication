# Rank-Based Estimation for GARCH: A Replication

This repository replicates the simulation study in

> Andrews, B. (2012). Rank-based estimation for GARCH processes. *Econometric Theory*, 28(5), 1037–1064.

It then extends the study in two ways: a direct comparison with Gaussian QMLE, and an application to S&P 500 returns.

## Summary

- **The replication matches.** Across all 12 settings in Table 4.1 of the paper, the mean and standard deviation of the estimates are close to the published values.
- **The method's advantage shows under heavy tails.** With normal noise, the rank estimator and QMLE perform about equally. With heavy-tailed t₃ noise, the rank estimator's error is roughly half that of QMLE.
- **It also gives a different answer on real data.** On S&P 500 returns, both methods produce nearly the same volatility path. The rank fit, however, implies higher volatility persistence (0.999 vs 0.981).

## Background

A GARCH(1,1) model describes how volatility clusters over time:

$$X_t = \sigma_t Z_t, \qquad \sigma_t^2 = \alpha_0 + \alpha_1 X_{t-1}^2 + \beta_1 \sigma_{t-1}^2$$

Gaussian QMLE is the standard way to estimate the parameters. It becomes unreliable, however, when the noise $Z_t$ is heavy-tailed.

Andrews' estimator works with the residuals $\ln X_t^2 - \ln \sigma_t^2$ and uses only their **ranks**. Extreme observations therefore have bounded influence, and the estimator does not need $E Z_t^4 < \infty$. The location of these residuals absorbs $\alpha_0$, so the estimator targets $\theta = (\alpha_1/\alpha_0,\ \beta_1)$.

## 1. Replication of Table 4.1

**Design (same as the paper):**
- True parameters $\alpha_0 = 0.01$, $\alpha_1 = 0.5$, $\beta_1 = 0.4$, so $\theta = (50,\ 0.4)$
- Noise: $N(0,1)$ or rescaled $t_3$
- Sample sizes $n = 250, 500, 2000$
- 1,000 replications for each setting, with weight function $\lambda_{t_7}$

| n | noise | param | mean (paper / ours) | SD (paper / ours) | 95% CI coverage % (paper / ours) |
|---|---|---|---|---|---|
| 250 | N(0,1) | θ₁ | 48.3 / 49.4 | 20.2 / 21.5 | 85.4 / 84.8 |
| 250 | N(0,1) | θ₂ | 0.378 / 0.374 | 0.124 / 0.117 | 92.6 / 89.3 |
| 250 | t₃ | θ₁ | 52.0 / 52.1 | 28.6 / 27.0 | 89.0 / 89.7 |
| 250 | t₃ | θ₂ | 0.369 / 0.377 | 0.178 / 0.177 | 91.0 / 86.6 |
| 500 | N(0,1) | θ₁ | 50.3 / 49.5 | 14.4 / 14.0 | 91.7 / 89.5 |
| 500 | N(0,1) | θ₂ | 0.389 / 0.388 | 0.079 / 0.078 | 94.8 / 93.7 |
| 500 | t₃ | θ₁ | 49.8 / 51.1 | 17.8 / 18.7 | 91.0 / 91.6 |
| 500 | t₃ | θ₂ | 0.385 / 0.389 | 0.122 / 0.120 | 95.1 / 92.0 |
| 2000 | N(0,1) | θ₁ | 49.8 / 49.7 | 7.0 / 6.9 | 94.1 / 93.2 |
| 2000 | N(0,1) | θ₂ | 0.398 / 0.397 | 0.038 / 0.037 | 96.6 / 94.5 |
| 2000 | t₃ | θ₁ | 50.4 / 50.6 | 8.8 / 9.4 | 95.6 / 93.9 |
| 2000 | t₃ | θ₂ | 0.399 / 0.396 | 0.057 / 0.055 | 97.6 / 95.6 |

Means and SDs agree within simulation noise. Coverage for θ₂ runs 1–4 points below the paper, most visibly at n = 250. This likely comes from the kernel-density step in the variance estimate, which the paper does not fully specify.

![SD comparison](figures/fig2_sd_vs_paper.png)

## 2. Extension: Rank Estimator vs. Gaussian QMLE

The paper compares the two methods only through asymptotic efficiency. Here both are fit to the same simulated series and compared by RMSE.

| n | noise | θ₁ RMSE (rank / QMLE) | β₁ RMSE (rank / QMLE) |
|---|---|---|---|
| 250 | N(0,1) | 21.5 / 19.3 | 0.120 / 0.119 |
| 250 | t₃ | **27.1 / 109.5** | **0.178 / 0.261** |
| 2000 | N(0,1) | 6.9 / 6.7 | 0.037 / 0.036 |
| 2000 | t₃ | **9.4 / 18.6** | **0.055 / 0.133** |

With normal noise, QMLE is slightly better, as theory predicts. With heavy tails, the rank estimator is far more stable.

![Rank vs QMLE](figures/fig1_rank_vs_qmle_n2000.png)

## 3. Application: S&P 500 Daily Returns

The paper's own example uses JPY/USD returns from 1993 to 2002. This application instead uses S&P 500 daily log-returns from 1999 to 2018 (n = 5,030).

| Method | α₁ | β₁ | α₁ + β₁ |
|---|---|---|---|
| Rank (λ_t7) | 0.102 | 0.897 (95% CI: 0.880–0.915) | 0.999 |
| Gaussian QMLE | 0.105 | 0.876 | 0.981 |
| Student-t MLE | 0.099 | 0.871 | 0.970 |

- The two methods give nearly identical volatility paths.
- After fitting, the squared residuals show no remaining autocorrelation (lag-1 ACF falls from 0.21 to −0.01).
- The rank fit implies higher persistence. One possible reason is that extreme returns around 2008 pull QMLE's estimate of β₁ down.

![S&P 500](figures/fig3_sp500_application.png)

## How to Run

```bash
pip install -r requirements.txt
cd src
gcc -O3 -shared -fPIC -o libdispersion.so dispersion.c -lm
python simulate.py 1000   # simulation study, about 3 minutes
python summarize.py       # tables and figures 1–2
python real_data.py       # S&P 500 application, figure 3
```

| File | Purpose |
|---|---|
| `src/rankgarch.py` | Estimator, weight functions, standard errors, simulation, QMLE |
| `src/dispersion.c` | Fast C implementation of the rank objective |
| `src/simulate.py` | Table 4.1 replication |
| `src/real_data.py` | S&P 500 application |
| `results/` | Raw simulation output and summary tables |

## Next Steps

- Table 4.2 (Wilcoxon weights)
- Order selection for higher-order GARCH models (Table 4.3)
- The paper's JPY/USD data, for a direct comparison
