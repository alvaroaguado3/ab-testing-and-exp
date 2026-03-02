"""
Sequential Testing
==================
Implements SPRT and alpha spending functions for continuous monitoring.

References:
    Wald, A. (1945). Sequential Tests of Statistical Hypotheses. Ann. Math. Stat.
    Johari et al. (2017). Always Valid Inference. arXiv:1512.04922.
    O'Brien, P.C. & Fleming, T.R. (1979). A Multiple Testing Procedure for
        Clinical Trials. Biometrics.
"""

import math
import numpy as np
from .stats import normal_ppf, normal_cdf


def sprt_proportions(
    n_control: int, x_control: int,
    n_treatment: int, x_treatment: int,
    p0: float, p1: float,
    alpha: float = 0.05,
    beta: float = 0.20
) -> dict:
    """
    Sequential Probability Ratio Test (SPRT) for proportions.

    The SPRT allows continuous monitoring of experiment results
    without inflating the false positive rate.

    At each interim look, compute the log-likelihood ratio:
        log(Λ) = log P(data | p1) - log P(data | p0)

    Stop and reject H₀ if Λ ≥ B = (1-β)/α
    Stop and accept H₀ if Λ ≤ A = β/(1-α)
    Continue otherwise.

    Parameters
    ----------
    n_control, x_control : int
        Observations and successes in control.
    n_treatment, x_treatment : int
        Observations and successes in treatment.
    p0 : float
        Null hypothesis rate (baseline conversion rate).
    p1 : float
        Alternative hypothesis rate (baseline + MDE).
    alpha : float
        Target Type I error rate.
    beta : float
        Target Type II error rate (1 - power).

    Returns
    -------
    dict with log_lambda, decision, A (lower bound), B (upper bound).

    Notes
    -----
    SPRT requires specifying H₁ exactly (p1 = p0 + MDE).
    For a more flexible approach, see Always Valid Inference (mSPRT).
    """
    # Decision boundaries
    A = math.log(beta / (1 - alpha))       # log lower bound (accept H₀)
    B = math.log((1 - beta) / alpha)       # log upper bound (reject H₀)

    # Log-likelihood ratio for each group
    # Assumes independent Binomial observations
    def log_lr_binomial(x, n, p0, p1):
        """Log likelihood ratio for binomial."""
        if x == 0:
            return n * math.log((1 - p1) / (1 - p0))
        elif x == n:
            return n * math.log(p1 / p0)
        else:
            return (x * math.log(p1 / p0)
                    + (n - x) * math.log((1 - p1) / (1 - p0)))

    log_lambda = (
        log_lr_binomial(x_control, n_control, p0, p0)  # H₀: control is p0
        + log_lr_binomial(x_treatment, n_treatment, p0, p1)  # H₁: treatment is p1
    )

    # For treatment effect: LR = P(data|H1) / P(data|H0)
    # Under H1: control ~ Bin(n, p0), treatment ~ Bin(n, p1)
    # Under H0: both ~ Bin(n, p0)
    log_lambda_corrected = log_lr_binomial(x_treatment, n_treatment, p0, p1)

    if log_lambda_corrected >= B:
        decision = 'reject_h0'
    elif log_lambda_corrected <= A:
        decision = 'accept_h0'
    else:
        decision = 'continue'

    return {
        'log_lambda': log_lambda_corrected,
        'A': A,
        'B': B,
        'decision': decision,
        'p_value_proxy': math.exp(-abs(log_lambda_corrected)),  # approximate
        'n_control': n_control,
        'n_treatment': n_treatment,
        'x_control': x_control,
        'x_treatment': x_treatment,
    }


def simulate_sprt_path(
    p_true: float,
    p0: float,
    p1: float,
    max_n: int = 5000,
    alpha: float = 0.05,
    beta: float = 0.20,
    seed: int = 42
) -> dict:
    """
    Simulate a sequential SPRT path over time.
    Useful for visualizing how the log-likelihood ratio evolves.

    Returns the full path of log-lambdas and the stopping time.
    """
    rng = np.random.default_rng(seed)
    A = math.log(beta / (1 - alpha))
    B = math.log((1 - beta) / alpha)

    log_lambda = 0.0
    log_lambdas = [0.0]
    stopped_at = None
    final_decision = 'continue'

    for i in range(1, max_n + 1):
        # One new observation from treatment
        obs = rng.binomial(1, p_true)
        # Update log-lambda (sequential update)
        if obs == 1:
            log_lambda += math.log(p1 / p0)
        else:
            log_lambda += math.log((1 - p1) / (1 - p0))

        log_lambdas.append(log_lambda)

        if log_lambda >= B:
            stopped_at = i
            final_decision = 'reject_h0'
            break
        elif log_lambda <= A:
            stopped_at = i
            final_decision = 'accept_h0'
            break

    return {
        'log_lambdas': np.array(log_lambdas),
        'A': A,
        'B': B,
        'stopped_at': stopped_at,
        'decision': final_decision,
        'n_observations': len(log_lambdas) - 1,
        'p_true': p_true,
    }


def alpha_spending_obrien_fleming(
    information_fraction: float,
    alpha_total: float = 0.05
) -> float:
    """
    O'Brien-Fleming alpha spending function.

    Computes the alpha to spend at a given information fraction t ∈ (0, 1].
    Very conservative early (spends almost no alpha at first look),
    spending most alpha near the final analysis.

    Parameters
    ----------
    information_fraction : float
        Fraction of total planned information/sample accumulated (0 to 1].
    alpha_total : float
        Total alpha budget.

    Returns
    -------
    float : Cumulative alpha spent up to this information fraction.

    Notes
    -----
    Lan-DeMets form: α_OBF(t) = 2 * [1 - Φ(z_{α/2} / √t)]
    """
    if not 0 < information_fraction <= 1:
        raise ValueError("information_fraction must be in (0, 1]")
    z_alpha = normal_ppf(1 - alpha_total / 2)
    alpha_spent = 2 * (1 - normal_cdf(z_alpha / math.sqrt(information_fraction)))
    return alpha_spent


def alpha_spending_pocock(
    information_fraction: float,
    alpha_total: float = 0.05
) -> float:
    """
    Pocock alpha spending function.

    Spends alpha equally at each look (on the log scale).
    More likely to stop early than O'Brien-Fleming, but loses more power.

    α_Pocock(t) = α_total * ln(1 + (e - 1) * t)
    """
    if not 0 < information_fraction <= 1:
        raise ValueError("information_fraction must be in (0, 1]")
    return alpha_total * math.log(1 + (math.e - 1) * information_fraction)


def compute_interim_boundaries(
    n_looks: int,
    alpha: float = 0.05,
    spending_function: str = 'obrien_fleming'
) -> np.ndarray:
    """
    Compute z-score boundaries for planned interim looks.

    Parameters
    ----------
    n_looks : int
        Number of planned interim analyses (including final).
    alpha : float
        Total alpha budget.
    spending_function : str
        'obrien_fleming' or 'pocock'.

    Returns
    -------
    np.ndarray : Critical z-values at each look.
    """
    fractions = np.linspace(1 / n_looks, 1.0, n_looks)

    if spending_function == 'obrien_fleming':
        spend_fn = alpha_spending_obrien_fleming
    elif spending_function == 'pocock':
        spend_fn = alpha_spending_pocock
    else:
        raise ValueError("spending_function must be 'obrien_fleming' or 'pocock'")

    cumulative_alpha = np.array([spend_fn(t, alpha) for t in fractions])
    # Incremental alpha at each look
    incremental_alpha = np.diff(np.concatenate([[0], cumulative_alpha]))

    # Critical z-value at each look (two-sided)
    z_boundaries = np.array([
        normal_ppf(1 - a / 2) for a in incremental_alpha
    ])

    return z_boundaries
