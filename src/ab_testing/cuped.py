"""
CUPED: Controlled-experiment Using Pre-Experiment Data
=======================================================
Implements variance reduction via pre-experiment covariates.

The key insight: by adjusting outcomes for pre-experiment user behavior,
we reduce within-group variance and gain statistical power without
increasing sample size.

References:
    Deng, A., Xu, Y., Kohavi, R., & Walker, T. (2013). Improving the
    Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment
    Data. WSDM 2013.
"""

import numpy as np
import math
from typing import Optional, Tuple


def cuped_adjustment(
    outcome: np.ndarray,
    covariate: np.ndarray,
    treatment: np.ndarray,
    verbose: bool = True
) -> dict:
    """
    Apply CUPED variance reduction to an outcome metric.

    Computes the adjusted outcome:
        Y_adj = Y - θ * (X - E[X])

    where θ = Cov(Y, X) / Var(X) is estimated from the full dataset
    (both control and treatment combined — the covariate is independent
    of treatment by design, so using the full dataset is valid).

    Parameters
    ----------
    outcome : array-like
        Observed outcome metric (Y) for each unit.
    covariate : array-like
        Pre-experiment covariate (X) for each unit.
        Must be measured BEFORE randomization.
    treatment : array-like
        Binary treatment indicator (0 = control, 1 = treatment).
    verbose : bool
        If True, print a summary of variance reduction achieved.

    Returns
    -------
    dict with keys:
        outcome_adjusted : np.ndarray
            CUPED-adjusted outcome values.
        theta : float
            CUPED coefficient.
        rho : float
            Pearson correlation between outcome and covariate.
        variance_reduction : float
            Fraction of variance removed (= 1 - ρ²).
        var_original : float
            Variance of original outcome.
        var_adjusted : float
            Variance of adjusted outcome.
        mean_control_original, mean_treatment_original : float
        mean_control_adjusted, mean_treatment_adjusted : float
        lift_original : float
            Raw observed lift.
        lift_adjusted : float
            CUPED-adjusted lift (same estimate, more precise).

    Notes
    -----
    The CUPED estimator is an unbiased estimator of the average treatment
    effect. The adjustment does not change the point estimate of the lift —
    it only reduces variance, making the estimate more precise.
    """
    Y = np.asarray(outcome, dtype=float)
    X = np.asarray(covariate, dtype=float)
    T = np.asarray(treatment, dtype=int)

    # Remove NaN
    valid = ~(np.isnan(Y) | np.isnan(X))
    Y, X, T = Y[valid], X[valid], T[valid]

    # CUPED theta: Cov(Y, X) / Var(X)
    # Estimated on full dataset (both groups)
    cov_yx = np.cov(Y, X, ddof=1)[0, 1]
    var_x = np.var(X, ddof=1)

    if var_x < 1e-10:
        raise ValueError("Covariate has near-zero variance — not useful for CUPED.")

    theta = cov_yx / var_x

    # Adjusted outcome
    Y_adj = Y - theta * (X - X.mean())

    # Correlation (for variance reduction estimate)
    rho = np.corrcoef(Y, X)[0, 1]
    var_original = np.var(Y, ddof=1)
    var_adjusted = np.var(Y_adj, ddof=1)
    variance_reduction = 1 - var_adjusted / var_original  # should ≈ ρ²

    # Group means
    ctrl, treat = T == 0, T == 1
    mean_c_orig = Y[ctrl].mean()
    mean_t_orig = Y[treat].mean()
    mean_c_adj = Y_adj[ctrl].mean()
    mean_t_adj = Y_adj[treat].mean()

    lift_orig = mean_t_orig - mean_c_orig
    lift_adj = mean_t_adj - mean_c_adj

    if verbose:
        print(f"CUPED Variance Reduction Summary")
        print(f"  Correlation (ρ):           {rho:.4f}")
        print(f"  θ (CUPED coefficient):     {theta:.4f}")
        print(f"  Variance original:          {var_original:.4f}")
        print(f"  Variance adjusted:          {var_adjusted:.4f}")
        print(f"  Variance reduction:         {variance_reduction:.2%} (≈ ρ² = {rho**2:.2%})")
        print(f"  Lift (original):            {lift_orig:+.4f}")
        print(f"  Lift (CUPED-adjusted):      {lift_adj:+.4f}")

    return {
        'outcome_adjusted': Y_adj,
        'theta': theta,
        'rho': rho,
        'variance_reduction': variance_reduction,
        'theoretical_reduction': rho ** 2,
        'var_original': var_original,
        'var_adjusted': var_adjusted,
        'mean_control_original': mean_c_orig,
        'mean_treatment_original': mean_t_orig,
        'mean_control_adjusted': mean_c_adj,
        'mean_treatment_adjusted': mean_t_adj,
        'lift_original': lift_orig,
        'lift_adjusted': lift_adj,
        'n_valid': int(valid.sum()),
    }


def cuped_sensitivity_gain(rho: float) -> dict:
    """
    Compute the sensitivity improvement from CUPED at a given correlation.

    Returns the equivalent sample size multiplier and percent savings.
    """
    if abs(rho) >= 1:
        raise ValueError("|rho| must be < 1")

    variance_reduction_factor = 1 - rho ** 2
    n_multiplier = 1 / variance_reduction_factor  # how many times more power
    pct_savings = rho ** 2 * 100

    return {
        'rho': rho,
        'rho_squared': rho ** 2,
        'variance_reduction_factor': variance_reduction_factor,
        'n_multiplier': n_multiplier,
        'pct_savings': pct_savings,
        'interpretation': (
            f"ρ={rho:.2f}: CUPED reduces required sample size by {pct_savings:.1f}%. "
            f"A 4-week experiment becomes a {4 * variance_reduction_factor:.1f}-week equivalent."
        )
    }
