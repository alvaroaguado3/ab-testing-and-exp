"""
Multi-Armed Bandit: Thompson Sampling
======================================
Implements Thompson Sampling with Beta-Binomial priors for
binary reward bandit problems.

Thompson Sampling is asymptotically optimal (Lai-Robbins regret bound)
and has excellent practical performance.

References:
    Thompson, W.R. (1933). On the Likelihood that One Unknown Probability
        Exceeds Another. Biometrika.
    Chapelle, O., & Li, L. (2011). An Empirical Evaluation of Thompson
        Sampling. NeurIPS 2011.
    Russo et al. (2018). A Tutorial on Thompson Sampling. Found. Trends ML.
"""

import numpy as np
import math
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Arm:
    """Represents one arm of a multi-armed bandit."""
    name: str
    prior_alpha: float = 1.0   # Beta prior pseudo-successes
    prior_beta: float = 1.0    # Beta prior pseudo-failures
    successes: int = 0
    failures: int = 0
    pulls: int = 0
    total_reward: float = 0.0

    @property
    def posterior_alpha(self) -> float:
        return self.prior_alpha + self.successes

    @property
    def posterior_beta(self) -> float:
        return self.prior_beta + self.failures

    @property
    def posterior_mean(self) -> float:
        return self.posterior_alpha / (self.posterior_alpha + self.posterior_beta)

    @property
    def empirical_rate(self) -> Optional[float]:
        return self.successes / self.pulls if self.pulls > 0 else None

    def sample_posterior(self, rng: np.random.Generator) -> float:
        """Draw one sample from the Beta posterior."""
        return rng.beta(self.posterior_alpha, self.posterior_beta)

    def update(self, reward: int):
        """Update arm with a binary reward (0 or 1)."""
        self.pulls += 1
        self.total_reward += reward
        if reward == 1:
            self.successes += 1
        else:
            self.failures += 1


class ThompsonSamplingBandit:
    """
    Multi-Armed Bandit with Thompson Sampling.

    Maintains a Beta(α, β) posterior for each arm and selects arms
    by sampling from posteriors — arms with uncertain but potentially
    high rates get explored, while dominant arms get exploited.

    Parameters
    ----------
    arms : list of str
        Names of the arms (variants).
    prior_alpha, prior_beta : float
        Beta prior parameters (1, 1 = flat/uninformative).
    seed : int
        Random seed for reproducibility.

    Example
    -------
    >>> bandit = ThompsonSamplingBandit(['control', 'variant_A', 'variant_B'])
    >>> for _ in range(1000):
    ...     arm_idx = bandit.select_arm()
    ...     reward = simulate_conversion(arm_idx)  # your function
    ...     bandit.update(arm_idx, reward)
    >>> print(bandit.summary())
    """

    def __init__(
        self,
        arms: List[str],
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
        seed: int = 42
    ):
        self.arms = [
            Arm(name=name, prior_alpha=prior_alpha, prior_beta=prior_beta)
            for name in arms
        ]
        self.rng = np.random.default_rng(seed)
        self.n_arms = len(arms)
        self.history = []   # (t, arm_idx, reward) for each pull

    def select_arm(self) -> int:
        """
        Select an arm using Thompson Sampling.
        Sample θ_k from Beta posterior for each arm, return argmax.
        """
        samples = [arm.sample_posterior(self.rng) for arm in self.arms]
        return int(np.argmax(samples))

    def update(self, arm_idx: int, reward: int):
        """Update the selected arm with observed reward (0 or 1)."""
        self.arms[arm_idx].update(reward)
        self.history.append((len(self.history), arm_idx, reward))

    def simulate(
        self,
        true_rates: List[float],
        n_rounds: int = 10000
    ) -> dict:
        """
        Simulate the bandit for n_rounds with known true conversion rates.

        Parameters
        ----------
        true_rates : list of float
            True conversion rate for each arm (ground truth).
        n_rounds : int
            Number of user arrivals to simulate.

        Returns
        -------
        dict with cumulative reward, regret, and allocation history.
        """
        if len(true_rates) != self.n_arms:
            raise ValueError("true_rates must have same length as arms.")

        cumulative_rewards = []
        cumulative_regret = []
        arm_allocations = [[] for _ in range(self.n_arms)]

        best_rate = max(true_rates)
        total_reward = 0
        total_regret = 0

        for t in range(n_rounds):
            arm_idx = self.select_arm()
            reward = int(self.rng.binomial(1, true_rates[arm_idx]))
            self.update(arm_idx, reward)

            total_reward += reward
            total_regret += best_rate - true_rates[arm_idx]

            cumulative_rewards.append(total_reward)
            cumulative_regret.append(total_regret)
            for k in range(self.n_arms):
                arm_allocations[k].append(self.arms[k].pulls)

        return {
            'cumulative_rewards': np.array(cumulative_rewards),
            'cumulative_regret': np.array(cumulative_regret),
            'arm_allocations': [np.array(a) for a in arm_allocations],
            'final_arm_pulls': [arm.pulls for arm in self.arms],
            'final_arm_rates': [arm.posterior_mean for arm in self.arms],
            'true_rates': true_rates,
            'best_arm': int(np.argmax(true_rates)),
            'selected_arm': int(np.argmax([arm.posterior_mean for arm in self.arms])),
        }

    def allocation_percentages(self) -> List[float]:
        """Current traffic allocation to each arm (as %)."""
        total_pulls = sum(arm.pulls for arm in self.arms)
        if total_pulls == 0:
            return [100 / self.n_arms] * self.n_arms
        return [100 * arm.pulls / total_pulls for arm in self.arms]

    def summary(self) -> str:
        lines = [f"\n{'='*60}", "  Thompson Sampling Bandit Summary", f"{'='*60}"]
        total_pulls = sum(arm.pulls for arm in self.arms)
        for arm in self.arms:
            pct = 100 * arm.pulls / total_pulls if total_pulls > 0 else 0
            lines.append(
                f"  {arm.name:20s} | "
                f"pulls={arm.pulls:6d} ({pct:5.1f}%) | "
                f"CVR={arm.empirical_rate:.4f}" if arm.empirical_rate is not None
                else f"  {arm.name:20s} | no pulls yet"
            )
        lines.append(f"{'='*60}")
        return "\n".join(lines)


def compare_bandit_vs_ab(
    true_rates: List[float],
    n_rounds: int = 10000,
    n_simulations: int = 200,
    seed: int = 42
) -> dict:
    """
    Compare Thompson Sampling vs. classical A/B testing on regret.

    Classical A/B test splits traffic equally for n_rounds/2, then
    sends all traffic to the winner for the second half.

    Returns cumulative regret for both approaches.
    """
    rng = np.random.default_rng(seed)
    best_rate = max(true_rates)
    n_arms = len(true_rates)

    ts_regrets = np.zeros(n_rounds)
    ab_regrets = np.zeros(n_rounds)

    for sim in range(n_simulations):
        # Thompson Sampling
        bandit = ThompsonSamplingBandit(
            [f'arm_{i}' for i in range(n_arms)],
            seed=seed + sim
        )
        result = bandit.simulate(true_rates, n_rounds)
        ts_regrets += result['cumulative_regret']

        # Classical A/B (equal split for first half, then commit)
        n_explore = n_rounds // 2
        regret = 0
        ab_regret_path = []

        # Exploration phase: equal allocation
        obs = {i: [] for i in range(n_arms)}
        for t in range(n_explore):
            arm = t % n_arms
            reward_val = rng.binomial(1, true_rates[arm])
            obs[arm].append(reward_val)
            regret += best_rate - true_rates[arm]
            ab_regret_path.append(regret)

        # Commit to best arm
        best_arm = max(obs, key=lambda k: np.mean(obs[k]) if obs[k] else 0)
        for _ in range(n_rounds - n_explore):
            regret += best_rate - true_rates[best_arm]
            ab_regret_path.append(regret)

        ab_regrets += np.array(ab_regret_path)

    return {
        'ts_mean_regret': ts_regrets / n_simulations,
        'ab_mean_regret': ab_regrets / n_simulations,
        'ts_final_regret': ts_regrets[-1] / n_simulations,
        'ab_final_regret': ab_regrets[-1] / n_simulations,
        'regret_savings': (ab_regrets[-1] - ts_regrets[-1]) / n_simulations,
    }
