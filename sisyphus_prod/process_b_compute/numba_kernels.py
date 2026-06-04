"""
Module 4: process_b_compute/numba_kernels.py
============================================
Sisyphus Multi-Horizon Cohort Trading Engine
--------------------------------------------
Eagerly compiled Numba @njit mathematical kernels for the compute engine.

Kernels bypass standard Python execution lag by compiling directly to
machine-level LLVM IR at import time (eager compilation via explicit
type-signature as first argument to @njit).

Kernels:
    - calculate_hurst_exponent_kernel   : Rescaled range (R/S) Hurst exponent
    - calculate_transfer_entropy_kernel : Shannon Transfer Entropy (binary binning)
"""

import numpy as np
from numba import njit, void, float64


# ---------------------------------------------------------------------------
# Kernel 1: Hurst Exponent via Rescaled Range (R/S) Analysis
# ---------------------------------------------------------------------------
# Signature void(float64[:], float64[:]) triggers eager AOT compilation.
# price_array  : raw price series (float64 1-D array)
# output_scalar: single-element float64 array used as output reference
# ---------------------------------------------------------------------------
@njit(void(float64[:], float64[:]), fastmath=True)
def calculate_hurst_exponent_kernel(price_array, output_scalar):
    """
    Calculates the Hurst Exponent H using the Rescaled Range (R/S) method
    applied to price *returns* (first differences), not raw prices.

    H ≈ 0.5  →  Random walk (no memory)
    H > 0.5  →  Persistent / trending series
    H < 0.5  →  Mean-reverting series

    The slope of log(R/S) ~ H * log(n) is estimated via OLS on log-log scale.

    Args:
        price_array  (float64[:]): Raw bid/ask price series.
        output_scalar (float64[:]): Single-element output array. output_scalar[0]
                                    is set to the computed Hurst exponent.
    """
    n = len(price_array)

    # Need at least 20 prices to compute meaningful returns and R/S
    if n < 20:
        output_scalar[0] = 0.5
        return

    # Step 1: Compute price returns Z[i] = price[i+1] - price[i]
    m = n - 1
    z = np.empty(m, dtype=np.float64)
    for i in range(m):
        z[i] = price_array[i + 1] - price_array[i]

    # Step 2: Define candidate lag windows
    # Covers the range 8 → 128 using exponential steps; capped to available m
    all_lags = np.array([8, 12, 16, 24, 32, 48, 64, 96, 128], dtype=np.float64)

    # Count valid lags (lag must fit at least one full sub-period inside m)
    valid_count = 0
    for lag in all_lags:
        if lag <= m:
            valid_count += 1

    # Fallback to tiny lags if price_array is very short
    if valid_count < 3:
        fallback_lags = np.array([4, 6, 8, 10], dtype=np.float64)
        valid_count = 0
        for lag in fallback_lags:
            if lag <= m:
                valid_count += 1
        if valid_count < 2:
            output_scalar[0] = 0.5
            return
        lags = fallback_lags[:valid_count]
    else:
        lags = all_lags[:valid_count]

    num_lags = len(lags)
    log_lags = np.empty(num_lags, dtype=np.float64)
    log_rs   = np.empty(num_lags, dtype=np.float64)

    # Step 3: Compute average R/S for each lag window k
    for idx in range(num_lags):
        k         = int(lags[idx])
        log_lags[idx] = np.log(lags[idx])
        num_sub   = m // k       # number of non-overlapping sub-periods
        rs_accum  = 0.0
        valid_sub = 0

        for p in range(num_sub):
            start = p * k

            # --- Mean of sub-period ---
            sub_mean = 0.0
            for i in range(k):
                sub_mean += z[start + i]
            sub_mean /= k

            # --- Mean-adjusted cumulative deviate series X_t ---
            # X_0 = 0, X_t = sum_{j=0}^{t-1}(z[j] - mean)
            cum_dev  = 0.0
            cum_min  = 0.0
            cum_max  = 0.0
            for i in range(k):
                cum_dev += z[start + i] - sub_mean
                if cum_dev < cum_min:
                    cum_min = cum_dev
                if cum_dev > cum_max:
                    cum_max = cum_dev

            # --- Range R ---
            r = cum_max - cum_min

            # --- Standard deviation S ---
            var = 0.0
            for i in range(k):
                diff = z[start + i] - sub_mean
                var += diff * diff
            var /= k
            s = var ** 0.5

            # Guard against zero standard deviation (flat sub-period)
            if s > 1e-12 and r > 0.0:
                rs_accum += r / s
                valid_sub += 1

        if valid_sub > 0:
            avg_rs = rs_accum / valid_sub
            if avg_rs > 0.0:
                log_rs[idx] = np.log(avg_rs)
            else:
                log_rs[idx] = 0.0
        else:
            log_rs[idx] = 0.0

    # Step 4: OLS linear regression on log-log scale → slope = H
    # H = (N*Σ(xi*yi) - Σ(xi)*Σ(yi)) / (N*Σ(xi²) - (Σ(xi))²)
    sum_x  = 0.0
    sum_y  = 0.0
    sum_xy = 0.0
    sum_xx = 0.0
    for i in range(num_lags):
        sum_x  += log_lags[i]
        sum_y  += log_rs[i]
        sum_xy += log_lags[i] * log_rs[i]
        sum_xx += log_lags[i] * log_lags[i]

    denom = num_lags * sum_xx - sum_x * sum_x
    if abs(denom) < 1e-12:
        output_scalar[0] = 0.5
        return

    slope = (num_lags * sum_xy - sum_x * sum_y) / denom

    # Clamp to [0.0, 1.0] — any valid H must sit in this range
    if slope < 0.0:
        slope = 0.0
    if slope > 1.0:
        slope = 1.0

    output_scalar[0] = slope


# ---------------------------------------------------------------------------
# Kernel 2: Transfer Entropy T_{X→Y} using Binary Binning
# ---------------------------------------------------------------------------
# T_{X→Y} measures how much knowing past X reduces uncertainty about future Y
# beyond what past Y already tells us.
#
# Binary binning: b[i] = 1 if ret[i] > 0 else 0
# Joint state index for (y_future, y_past, x_past) in base-2:
#   state = y_future * 4 + y_past * 2 + x_past  →  8 states total
# ---------------------------------------------------------------------------
@njit(void(float64[:], float64[:], float64[:]), fastmath=True)
def calculate_transfer_entropy_kernel(x_returns, y_returns, output_scalar):
    """
    Computes the Shannon Transfer Entropy T_{X→Y} with lag-1 binary binning.

    T_{X→Y} = H(Y_future | Y_past) - H(Y_future | Y_past, X_past)
             = Σ p(y_f, y_p, x_p) * log2[ p(y_f | y_p, x_p) / p(y_f | y_p) ]

    Binary binning: b = 1 if return > 0 else 0
    State encoding:  idx = y_future*4 + y_past*2 + x_past  (8 joint states)

    Args:
        x_returns    (float64[:]): Return series for USD/JPY (source X).
        y_returns    (float64[:]): Return series for EUR/JPY (target Y).
        output_scalar (float64[:]): Single-element output for T_{X→Y} result.
    """
    nx = len(x_returns)
    ny = len(y_returns)
    n  = nx if nx < ny else ny

    # Minimum 20 observations for a meaningful TE estimate
    if n < 20:
        output_scalar[0] = 0.0
        return

    # Step 1: Binary-bin both return series
    bx = np.empty(n, dtype=np.int32)
    by = np.empty(n, dtype=np.int32)
    for i in range(n):
        bx[i] = 1 if x_returns[i] > 0.0 else 0
        by[i] = 1 if y_returns[i] > 0.0 else 0

    # Step 2: Count joint states p(y_future, y_past, x_past) using lag-1
    # Triplet: (by[t], by[t-1], bx[t-1]) → 8 possible states (2³)
    joint_counts  = np.zeros(8,  dtype=np.float64)   # p(y_f, y_p, x_p)
    cond_y_counts = np.zeros(4,  dtype=np.float64)   # p(y_p, x_p)  marginal
    y_pair_counts = np.zeros(4,  dtype=np.float64)   # p(y_f, y_p)
    y_past_counts = np.zeros(2,  dtype=np.float64)   # p(y_p)        marginal

    num_samples = 0
    for t in range(1, n):
        yf = by[t]        # y future
        yp = by[t - 1]    # y past
        xp = bx[t - 1]    # x past

        joint_idx   = yf * 4 + yp * 2 + xp
        cond_y_idx  = yp * 2 + xp
        y_pair_idx  = yf * 2 + yp

        joint_counts[joint_idx]   += 1.0
        cond_y_counts[cond_y_idx] += 1.0
        y_pair_counts[y_pair_idx] += 1.0
        y_past_counts[yp]         += 1.0
        num_samples += 1

    if num_samples == 0:
        output_scalar[0] = 0.0
        return

    ns = float(num_samples)

    # Step 3: Compute TE via Shannon entropy difference
    # T_{X→Y} = Σ_{y_f,y_p,x_p} p(y_f,y_p,x_p) * log2[p(y_f|y_p,x_p)/p(y_f|y_p)]
    te = 0.0
    for yf in range(2):
        for yp in range(2):
            for xp in range(2):
                joint_idx  = yf * 4 + yp * 2 + xp
                cond_y_idx = yp * 2 + xp
                y_pair_idx = yf * 2 + yp
                y_past_idx = yp

                p_joint = joint_counts[joint_idx] / ns
                if p_joint < 1e-12:
                    continue

                p_cond_yx  = cond_y_counts[cond_y_idx] / ns   # p(y_p, x_p)
                p_y_pair   = y_pair_counts[y_pair_idx]  / ns   # p(y_f, y_p)
                p_y_past   = y_past_counts[y_past_idx]  / ns   # p(y_p)

                # p(y_f | y_p, x_p) = p(y_f, y_p, x_p) / p(y_p, x_p)
                # p(y_f | y_p)      = p(y_f, y_p)      / p(y_p)
                if p_cond_yx < 1e-12 or p_y_past < 1e-12 or p_y_pair < 1e-12:
                    continue

                log_ratio = np.log(p_joint * p_y_past / (p_cond_yx * p_y_pair))
                te += p_joint * log_ratio

    # Convert nats → bits (log base-2)
    # log2(x) = ln(x) / ln(2), already applied via natural log above
    # TE in nats; convert to bits by dividing by ln(2) ≈ 0.6931
    te_bits = te / 0.6931471805599453

    # Clamp to [0.0, 1.0] — negative values indicate insufficient data
    if te_bits < 0.0:
        te_bits = 0.0

    output_scalar[0] = te_bits


# ---------------------------------------------------------------------------
# Force eager compilation at module import by calling each kernel once with
# correctly typed dummy data. This eliminates first-call JIT latency.
# ---------------------------------------------------------------------------
def _warmup_kernels():
    """Trigger AOT compilation of all kernels at module import time."""
    dummy_prices   = np.cumsum(np.random.randn(100)).astype(np.float64)
    dummy_returns  = np.diff(dummy_prices)
    out = np.zeros(1, dtype=np.float64)

    calculate_hurst_exponent_kernel(dummy_prices, out)
    calculate_transfer_entropy_kernel(dummy_returns, dummy_returns, out)


_warmup_kernels()
