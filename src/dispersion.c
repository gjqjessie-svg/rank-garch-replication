/*
 * Rank-based dispersion function for GARCH(1,1), following Andrews (2012),
 * "Rank-Based Estimation for GARCH Processes", Econometric Theory 28(5).
 *
 *   sigma~_1^2 = 1
 *   sigma~_t^2 = 1 + theta1 * X_{t-1}^2 + theta2 * sigma~_{t-1}^2,   t = 2..n
 *   eps_t      = ln(X_t^2) - ln(sigma~_t^2),                         t = 2..n
 *   D(theta)   = sum_k lambda(k / (N + 1)) * (eps_(k) - mean(eps)),  N = n - 1
 *
 * lam[k-1] holds lambda(k / (N + 1)) for k = 1..N (precomputed in Python).
 * logx2[t] holds ln(X_t^2), x2[t] holds X_t^2 (0-indexed, length n).
 * work must have room for N doubles.
 */
#include <stdlib.h>
#include <math.h>

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

double dispersion(double theta1, double theta2, const double *x2,
                  const double *logx2, int n, const double *lam, double *work) {
    int N = n - 1;
    double s2 = 1.0, sum = 0.0;
    for (int t = 1; t < n; t++) {
        s2 = 1.0 + theta1 * x2[t - 1] + theta2 * s2;
        double e = logx2[t] - log(s2);
        work[t - 1] = e;
        sum += e;
    }
    double mean = sum / N;
    qsort(work, N, sizeof(double), cmp_double);
    double D = 0.0;
    for (int k = 0; k < N; k++) D += lam[k] * (work[k] - mean);
    return D;
}
