"""
Bayesian A/B Testing: Beta-Binomial Conjugate Model
====================================================
Implements the Beta-Binomial model for binary metrics.
Provides:
  - Posterior updating
  - P(treatment > control)
  - Expected loss framework
  - Credible intervals

References:
    Scott, S.L. (2010). A Modern Bayesian Look at the Multi-Armed Bandit.
    VanderPlas, J. (2014). Frequentism and Bayesianism series.
    Stucchio, C. (2015). Bayesian A/B Testing at VWO.
"""

import math
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class BetaPosterior:
    """Beta(alpha, beta) posterior distribution for a conversion rate."""
    alpha: float  # successes + prior_alpha
    beta: float   # failures + prior_beta

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def variance(self) -> float:
        a, b = self.alpha, self.beta
        return (a * b) / ((a + b) ** 2 * (a + b + 1))

    @property
    def std(self) -> float:
        return math.sqrt(self.variance)

    @property
    def mode(self) -> Optional[float]:
        if self.alpha > 1 and self.beta > 1:
            return (self.alpha - 1) / (self.alpha + self.beta - 2)
        return None

    def credible_interval(self, alpha: float = 0.05) -> tuple:
        """Compute (1-alpha) highest density credible interval."""
        lo = _beta_ppf(alpha / 2, self.alpha, self.beta)
        hi = _beta_ppf(1 - alpha / 2, self.alpha, self.beta)
        return (lo, hi)

    def sample(self, n: int = 10000, seed: Optional[int] = None) -> np.ndarray:
        """Draw samples from the posterior."""
        rng = np.random.default_rng(seed)
        return rng.beta(self.alpha, self.beta, size=n)


class BetaBinomialAB:
    """
    Bayesian A/B test using the Beta-Binomial conjugate model.

    The Beta distribution is the conjugate prior for the Binomial likelihood.
    This makes posterior updating analytically exact:
        Prior:      p ~ Beta(α₀, β₀)
        Likelihood: x | p ~ Binomial(n, p)
        Posterior:  p | x ~ Beta(α₀ + x, β₀ + n - x)

    Parameters
    ----------
    prior_alpha : float
        Prior pseudo-successes. Beta(1,1) is the flat (uninformative) prior.
        Use empirically calibrated priors when available.
    prior_beta : float
        Prior pseudo-failures.
    n_samples : int
        Monte Carlo samples for computing P(B > A) and expected loss.
    seed : int
        Random seed for reproducibility.

    Example
    -------
    >>> model = BetaBinomialAB()
    >>> model.update_control(n=5000, x=250)
    >>> model.update_treatment(n=5000, x=285)
    >>> result = model.analyze()
    >>> print(result)
    """

    def __init__(
        self,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
        n_samples: int = 100_000,
        seed: int = 42
    ):
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.n_samples = n_samples
        self.rng = np.random.default_rng(seed)

        # Running observation counts
        self._n_c = 0
        self._x_c = 0
        self._n_t = 0
        self._x_t = 0

    def update_control(self, n: int, x: int) -> 'BetaBinomialAB':
        """Add observations from control group."""
        self._n_c += n
        self._x_c += x
        return self

    def update_treatment(self, n: int, x: int) -> 'BetaBinomialAB':
        """Add observations from treatment group."""
        self._n_t += n
        self._x_t += x
        return self

    @property
    def posterior_control(self) -> BetaPosterior:
        return BetaPosterior(
            alpha=self.prior_alpha + self._x_c,
            beta=self.prior_beta + self._n_c - self._x_c
        )

    @property
    def posterior_treatment(self) -> BetaPosterior:
        return BetaPosterior(
            alpha=self.prior_alpha + self._x_t,
            beta=self.prior_beta + self._n_t - self._x_t
        )

    def prob_treatment_better(self) -> float:
        """
        P(p_treatment > p_control) via Monte Carlo simulation.

        This is the probability that the treatment variant has a higher
        true conversion rate than the control.
        """
        p_c = self.posterior_control.sample(self.n_samples, seed=1)
        p_t = self.posterior_treatment.sample(self.n_samples, seed=2)
        return float((p_t > p_c).mean())

    def expected_loss(self) -> dict:
        """
        Expected loss framework (Stucchio, 2015).

        E[loss | choose treatment] = E[max(p_control - p_treatment, 0)]
        E[loss | choose control]   = E[max(p_treatment - p_control, 0)]

        The expected loss is the expected opportunity cost of making the
        wrong decision. Choose treatment when E[loss | choose treatment] is
        below your acceptable loss threshold.
        """
        p_c = self.posterior_control.sample(self.n_samples, seed=1)
        p_t = self.posterior_treatment.sample(self.n_samples, seed=2)

        loss_if_choose_treatment = np.maximum(p_c - p_t, 0).mean()
        loss_if_choose_control = np.maximum(p_t - p_c, 0).mean()

        return {
            'loss_if_choose_treatment': float(loss_if_choose_treatment),
            'loss_if_choose_control': float(loss_if_choose_control),
        }

    def posterior_distribution_of_lift(self, n_samples: int = None) -> np.ndarray:
        """
        Posterior distribution of the absolute lift (p_t - p_c).
        Returns array of Monte Carlo samples.
        """
        ns = n_samples or self.n_samples
        p_c = self.posterior_control.sample(ns, seed=3)
        p_t = self.posterior_treatment.sample(ns, seed=4)
        return p_t - p_c

    def analyze(
        self,
        credible_interval_alpha: float = 0.05,
        loss_threshold: float = 0.001
    ) -> dict:
        """
        Full Bayesian analysis.

        Parameters
        ----------
        credible_interval_alpha : float
            Used to compute (1-α) credible intervals.
        loss_threshold : float
            Expected loss threshold for decision-making.
            If expected loss from choosing treatment < threshold,
            the model recommends shipping treatment.

        Returns
        -------
        dict with all Bayesian metrics.
        """
        post_c = self.posterior_control
        post_t = self.posterior_treatment
        prob_better = self.prob_treatment_better()
        losses = self.expected_loss()
        lift_samples = self.posterior_distribution_of_lift()

        # Credible interval on lift
        lift_ci = (
            float(np.percentile(lift_samples, 100 * credible_interval_alpha / 2)),
            float(np.percentile(lift_samples, 100 * (1 - credible_interval_alpha / 2)))
        )

        # Decision recommendation
        decision = 'ship treatment' if losses['loss_if_choose_treatment'] < loss_threshold else \
                   'keep control' if losses['loss_if_choose_control'] < loss_threshold else \
                   'continue experiment'

        result = {
            # Posteriors
            'posterior_control_mean': post_c.mean,
            'posterior_treatment_mean': post_t.mean,
            'posterior_control_ci': post_c.credible_interval(credible_interval_alpha),
            'posterior_treatment_ci': post_t.credible_interval(credible_interval_alpha),

            # Key decision metrics
            'prob_treatment_better': prob_better,
            'expected_lift_mean': float(lift_samples.mean()),
            'expected_lift_ci': lift_ci,

            # Expected loss
            'expected_loss_treat': losses['loss_if_choose_treatment'],
            'expected_loss_control': losses['loss_if_choose_control'],
            'loss_threshold': loss_threshold,

            # Decision
            'recommendation': decision,

            # Observations
            'n_control': self._n_c,
            'x_control': self._x_c,
            'n_treatment': self._n_t,
            'x_treatment': self._x_t,
        }

        return result

    def __str__(self) -> str:
        r = self.analyze()
        return (
            f"\n{'='*55}\n"
            f"  Bayesian Beta-Binomial A/B Test\n"
            f"{'='*55}\n"
            f"  Control:   {self._x_c}/{self._n_c} = {r['posterior_control_mean']:.4f}\n"
            f"  Treatment: {self._x_t}/{self._n_t} = {r['posterior_treatment_mean']:.4f}\n"
            f"  P(B > A):  {r['prob_treatment_better']:.3%}\n"
            f"  Expected lift: {r['expected_lift_mean']:+.4f} "
            f"(95% CI: [{r['expected_lift_ci'][0]:+.4f}, {r['expected_lift_ci'][1]:+.4f}])\n"
            f"  E[loss | treat]: {r['expected_loss_treat']:.5f}\n"
            f"  E[loss | ctrl]:  {r['expected_loss_control']:.5f}\n"
            f"  Recommendation: {r['recommendation'].upper()}\n"
            f"{'='*55}"
        )


# ──────────────────────────────────────────────
# Beta distribution utilities
# ──────────────────────────────────────────────

def _beta_ppf(p: float, a: float, b: float) -> float:
    """
    Inverse CDF (quantile function) of the Beta(a, b) distribution.
    Uses Newton-Raphson on the regularized incomplete beta function.
    """
    from .stats import _regularized_beta

    if p <= 0:
        return 0.0
    if p >= 1:
        return 1.0

    # Initial guess using normal approximation
    mu = a / (a + b)
    sigma = math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
    from .stats import normal_ppf
    x = mu + sigma * normal_ppf(p)
    x = max(1e-8, min(1 - 1e-8, x))

    # Newton-Raphson
    for _ in range(100):
        cdf_x = _regularized_beta(x, a, b)
        # PDF of Beta(a, b) at x
        log_pdf = (a - 1) * math.log(x) + (b - 1) * math.log(1 - x) - _log_beta(a, b)
        pdf_x = math.exp(log_pdf) if log_pdf > -700 else 0
        if pdf_x < 1e-20:
            break
        x_new = x - (cdf_x - p) / pdf_x
        x_new = max(1e-8, min(1 - 1e-8, x_new))
        if abs(x_new - x) < 1e-10:
            return x_new
        x = x_new
    return x


def _log_beta(a: float, b: float) -> float:
    """Log of the Beta function B(a, b) = Γ(a)Γ(b)/Γ(a+b)."""
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
