"""
Statistical Power and Sample Size Calculations
===============================================
Provides sample size calculations for proportions and means,
and power curves for visualizing the power/sample size tradeoff.

References:
    Cohen, J. (1988). Statistical Power Analysis for the Behavioral Sciences, 2nd ed.
    Deng, A., et al. (2013). CUPED. WSDM.
"""

import math
import numpy as np
from .stats import normal_ppf, normal_cdf


def sample_size_proportions(
    p_baseline: float,
    mde_absolute: float,
    alpha: float = 0.05,
    power: float = 0.80,
    two_sided: bool = True,
    ratio: float = 1.0
) -> dict:
    """
    Calculate sample size for a proportion metric (z-test).

    Parameters
    ----------
    p_baseline : float
        Baseline conversion rate (0 to 1).
    mde_absolute : float
        Minimum detectable effect in absolute terms
        (e.g., 0.01 for 1 percentage point).
    alpha : float
        Type I error rate (significance level). Default 0.05.
    power : float
        Desired statistical power (1 - β). Default 0.80.
    two_sided : bool
        Whether to use a two-sided test. Default True.
    ratio : float
        Ratio of treatment to control sample size (1.0 = equal split).

    Returns
    -------
    dict with keys:
        n_control, n_treatment, n_total,
        p_control, p_treatment, mde_relative,
        alpha, power, z_alpha, z_beta

    Notes
    -----
    Formula from Fleiss et al. (2003):
        n = (z_α + z_β)² * [p₁(1-p₁) + p₂(1-p₂)] / δ²
    """
    if not 0 < p_baseline < 1:
        raise ValueError("p_baseline must be in (0, 1)")
    if mde_absolute <= 0:
        raise ValueError("mde_absolute must be positive")

    p_c = p_baseline
    p_t = p_baseline + mde_absolute

    alpha_adj = alpha / 2 if two_sided else alpha
    z_alpha = normal_ppf(1 - alpha_adj)
    z_beta = normal_ppf(power)

    # Fleiss formula (two independent proportions)
    n_control = (
        (z_alpha + z_beta) ** 2
        * (p_c * (1 - p_c) + p_t * (1 - p_t) / ratio)
        / mde_absolute ** 2
    )
    n_control = math.ceil(n_control)
    n_treatment = math.ceil(n_control * ratio)

    return {
        'n_control': n_control,
        'n_treatment': n_treatment,
        'n_total': n_control + n_treatment,
        'p_control': p_c,
        'p_treatment': p_t,
        'mde_absolute': mde_absolute,
        'mde_relative': mde_absolute / p_c,
        'alpha': alpha,
        'power': power,
        'z_alpha': z_alpha,
        'z_beta': z_beta,
    }


def sample_size_means(
    mean_baseline: float,
    std_baseline: float,
    mde_absolute: float,
    alpha: float = 0.05,
    power: float = 0.80,
    two_sided: bool = True,
    ratio: float = 1.0
) -> dict:
    """
    Calculate sample size for a continuous metric (t-test).

    Parameters
    ----------
    mean_baseline : float
        Baseline mean value.
    std_baseline : float
        Within-group standard deviation.
    mde_absolute : float
        Minimum detectable effect (absolute difference in means).
    alpha, power, two_sided, ratio : same as sample_size_proportions.

    Returns
    -------
    dict with sample size information.

    Notes
    -----
    Formula: n = 2 * (z_α + z_β)² * σ² / δ²
    Assumes equal variances for simplicity; use CUPED to reduce σ.
    """
    alpha_adj = alpha / 2 if two_sided else alpha
    z_alpha = normal_ppf(1 - alpha_adj)
    z_beta = normal_ppf(power)

    n_control = (
        (z_alpha + z_beta) ** 2
        * std_baseline ** 2
        * (1 + 1 / ratio)
        / mde_absolute ** 2
    )
    n_control = math.ceil(n_control)
    n_treatment = math.ceil(n_control * ratio)

    return {
        'n_control': n_control,
        'n_treatment': n_treatment,
        'n_total': n_control + n_treatment,
        'mean_baseline': mean_baseline,
        'std_baseline': std_baseline,
        'mde_absolute': mde_absolute,
        'mde_relative': mde_absolute / abs(mean_baseline) if mean_baseline != 0 else float('nan'),
        'cohen_d': mde_absolute / std_baseline,
        'alpha': alpha,
        'power': power,
    }


def compute_power(
    n_per_group: int,
    p_baseline: float = None,
    mde_absolute: float = None,
    std: float = None,
    alpha: float = 0.05,
    two_sided: bool = True,
    metric_type: str = 'proportion'
) -> float:
    """
    Compute statistical power given sample size and effect size.

    Parameters
    ----------
    n_per_group : int
        Observations per group.
    p_baseline : float
        Baseline conversion rate (for proportion metrics).
    mde_absolute : float
        Minimum detectable effect size.
    std : float
        Standard deviation (for continuous metrics).
    alpha : float
        Significance level.
    two_sided : bool
    metric_type : str
        'proportion' or 'mean'.

    Returns
    -------
    float : Statistical power (0 to 1).
    """
    alpha_adj = alpha / 2 if two_sided else alpha
    z_alpha = normal_ppf(1 - alpha_adj)

    if metric_type == 'proportion':
        if p_baseline is None or mde_absolute is None:
            raise ValueError("Provide p_baseline and mde_absolute for proportion metrics")
        p_t = p_baseline + mde_absolute
        se = math.sqrt(
            p_baseline * (1 - p_baseline) / n_per_group
            + p_t * (1 - p_t) / n_per_group
        )
        z_effect = mde_absolute / se
    else:
        if std is None or mde_absolute is None:
            raise ValueError("Provide std and mde_absolute for mean metrics")
        se = std * math.sqrt(2 / n_per_group)
        z_effect = mde_absolute / se

    power_val = normal_cdf(z_effect - z_alpha)
    if two_sided:
        power_val += normal_cdf(-z_effect - z_alpha)

    return float(np.clip(power_val, 0, 1))


def power_curve(
    p_baseline: float,
    mde_values: np.ndarray,
    n_per_group: int,
    alpha: float = 0.05
) -> np.ndarray:
    """
    Compute power for a range of MDE values at a fixed sample size.
    Useful for visualizing the power-MDE tradeoff.
    """
    return np.array([
        compute_power(n_per_group, p_baseline=p_baseline,
                      mde_absolute=mde, alpha=alpha)
        for mde in mde_values
    ])


def sample_size_curve(
    p_baseline: float,
    mde_values: np.ndarray,
    power: float = 0.80,
    alpha: float = 0.05
) -> np.ndarray:
    """
    Compute required sample size per group across a range of MDE values.
    Useful for planning experiments.
    """
    return np.array([
        sample_size_proportions(p_baseline, mde, alpha=alpha, power=power)['n_control']
        for mde in mde_values
    ])


def cuped_effective_n(n_original: int, rho: float) -> dict:
    """
    Calculate the effective sample size after CUPED variance reduction.

    CUPED reduces variance by factor (1 - ρ²), equivalent to needing
    only (1 - ρ²) of the original sample size.

    Parameters
    ----------
    n_original : int
        Sample size without CUPED.
    rho : float
        Correlation between pre-experiment covariate and outcome metric.

    Returns
    -------
    dict with variance_reduction and effective_n_needed.
    """
    variance_reduction = 1 - rho ** 2
    effective_n = math.ceil(n_original * variance_reduction)
    return {
        'n_original': n_original,
        'rho': rho,
        'variance_reduction_factor': variance_reduction,
        'effective_n_needed': effective_n,
        'percent_savings': (1 - variance_reduction) * 100,
    }
