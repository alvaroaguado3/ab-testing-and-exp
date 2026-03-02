# Advanced Methods in Experimentation

## CUPED: Variance Reduction via Pre-Experiment Data

### The Problem
Your experiment needs 100k users per group to detect a 2% conversion lift with 80% power. Your traffic gives you 50k per group per week. You're looking at a 4-week experiment. Can you do better?

Yes. By using pre-experiment data about each user to reduce within-group variance, you can often achieve the same statistical power with 30-50% fewer users.

### The Method (Deng et al., 2013)

CUPED (Controlled-experiment Using Pre-Experiment Data) adjusts the outcome variable using a covariate that is:
1. Correlated with the outcome metric
2. Independent of treatment assignment (measured before randomization)

The adjusted metric is:
```
Y_adj = Y - θ * (X - E[X])
```

Where:
- Y is the observed metric
- X is the pre-experiment covariate (e.g., last week's conversion rate for each user)
- θ = Cov(Y, X) / Var(X)  (the OLS coefficient from regressing Y on X)
- E[X] is the mean of X

The variance of Y_adj is:
```
Var(Y_adj) = Var(Y) * (1 - ρ²)
```

Where ρ is the correlation between Y and X.

**Sensitivity improvement**: If pre-experiment conversion correlates at ρ = 0.7 with experiment-period conversion:
```
Variance reduction = 1 - ρ² = 1 - 0.49 = 51%
```
You need half the sample size. Or equivalently, your sensitivity doubles.

### What Makes a Good CUPED Covariate?
- **Same metric in the pre-period**: If you're testing revenue, use pre-experiment revenue
- **Recent history**: Last 2-4 weeks typically works better than last year
- **Must be pre-randomization**: Any post-randomization covariate introduces bias

Microsoft reported 20-50% sensitivity improvements using CUPED across their experimentation platform (Deng et al., 2013).

---

## Sequential Testing: Solving the Peeking Problem

Sequential testing allows you to continuously monitor your experiment and stop early when you have enough evidence — without inflating your false positive rate.

### Sequential Probability Ratio Test (SPRT)

Developed by Wald (1945), SPRT computes the likelihood ratio:
```
Λ_n = P(data | H₁) / P(data | H₀)
```

Stop and reject H₀ if Λ_n ≥ B  (where B ≈ (1-β)/α)
Stop and accept H₀ if Λ_n ≤ A  (where A ≈ β/(1-α))
Continue otherwise.

For proportions:
```
Λ_n = (p₁/p₀)^x_n * ((1-p₁)/(1-p₀))^(n-x_n)
```

Where p₀ is the baseline rate under H₀ and p₁ is the rate under H₁ (H₁ specifies the exact effect size).

### Always Valid Inference (mSPRT)

Johari et al. (2017) proposed a mixture SPRT that works without specifying the exact H₁:

The key insight: instead of a point null, use a mixed null over all possible effect sizes. This produces "always valid" p-values — p-values you can compute at any time and stop whenever p < α without inflating type I error.

This is now implemented at LinkedIn and Optimizely.

### Alpha Spending Functions

For planned interim analyses (e.g., you want to look at day 7 and day 14 of a 28-day experiment), alpha spending functions allocate your overall α budget across interim looks:

**O'Brien-Fleming**: Spends very little α early (very conservative at early looks), most at the final look. Preserves most power.

**Pocock**: Equal α spending at each look. More likely to stop early but loses more power.

**Kim-DeMets**: Flexible parameterized family between OB-F and Pocock.

---

## Bayesian A/B Testing

### Why Bayesian?

The frequentist framework forces binary decisions (reject/don't reject) and gives no direct probability statement about which variant is better.

The Bayesian framework gives you exactly what business people want:
- "Probability that B is better than A" = 94.3%
- "Expected loss from choosing B" = 0.02% conversion rate

### Beta-Binomial Model

For binary metrics (conversion rate):

**Prior**: Beta(α, β) distribution on conversion rate p
- Beta(1, 1) is the flat (uninformative) prior
- Beta(10, 190) encodes "I believe baseline is ~5% with moderate confidence"

**Likelihood**: n conversions out of N trials ~ Binomial(N, p)

**Posterior**: Beta(α + conversions, β + non-conversions)

This is the conjugate prior for the binomial — the posterior is analytically tractable.

**Probability B > A**:
```
P(p_B > p_A) = integral of P(p_B > p_A | data)
```

Computed by Monte Carlo simulation or the regularized incomplete beta function.

**Expected Loss**:
```
E[loss | choose B] = E[max(p_A - p_B, 0)]
```

Stop when expected loss < threshold (e.g., 0.1% of baseline rate).

### Prior Sensitivity

The choice of prior matters most when you have few observations. With 10,000+ observations per group, the likelihood dominates and the prior choice is irrelevant. With 500 observations, it matters.

**Industry practice**: Use an empirically calibrated prior from historical data. If you've run 100 similar experiments, the distribution of effects informs a sensible prior.

---

## Multi-Armed Bandits

### When A/B Testing Falls Short

Classical A/B testing optimizes for inference (learning the true effect) rather than reward (maximizing conversions during the experiment). In a 4-week test with 50% of traffic on a clearly losing variant, you've left conversions on the table.

Bandits continuously reallocate traffic toward better-performing variants, balancing exploration (learning) with exploitation (earning).

### Thompson Sampling

Maintain a Beta(α_k, β_k) posterior for each arm k. At each user arrival:
1. Sample θ_k ~ Beta(α_k, β_k) for each arm
2. Show the arm with the highest sample θ_k*
3. Update the posterior based on the outcome

Thompson Sampling is asymptotically optimal (Lai & Robbins regret bound) and has excellent practical performance (Chapelle & Li, 2011).

### When to Use Bandits vs. A/B Tests

| Factor | Prefer A/B Test | Prefer Bandit |
|--------|----------------|---------------|
| **Goal** | Inference (estimate effect precisely) | Reward (maximize metric during experiment) |
| **Number of variants** | 2-4 | Can handle many (10+) |
| **Effect size** | Need precise estimate | Direction is enough |
| **Experiment duration** | Long, fixed | Continuous, adaptive |
| **Interference** | No carryover between variants | Variants affect each other |
| **Reporting** | Causal inference required | Operational optimization |

**Google's rule of thumb**: Use A/B testing for major product decisions that need causal evidence. Use bandits for continuous optimization problems (which ad to show, which price to display).

---

## Heterogeneous Treatment Effects (HTE)

The average treatment effect may mask large heterogeneity. A feature that's neutral on average might be strongly positive for mobile users and strongly negative for desktop users.

### Subgroup Analysis (with caveats)
Test the same hypothesis in pre-specified subgroups. Apply Bonferroni or FDR correction for the number of subgroups tested.

### Machine Learning for HTE
Causal forests (Wager & Athey, 2018) and meta-learners (T-learner, S-learner, X-learner) estimate individualized treatment effects without pre-specifying subgroups.

**Use case**: Uber estimated rider-level price sensitivity using causal forests, enabling personalized surge pricing communication. Different riders saw different explanations based on their predicted sensitivity.

---

## References

- Deng, A., Xu, Y., Kohavi, R., & Walker, T. (2013). Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data. *WSDM 2013*.
- Johari, R., Pekelis, L., & Walsh, D. (2017). Always Valid Inference: Bringing Sequential Analysis to A/B Testing. *arXiv:1512.04922*.
- Chapelle, O., & Li, L. (2011). An Empirical Evaluation of Thompson Sampling. *NeurIPS 2011*.
- Wager, S., & Athey, S. (2018). Estimation and Inference of Heterogeneous Treatment Effects using Random Forests. *Journal of the American Statistical Association*.
- Wald, A. (1945). Sequential Tests of Statistical Hypotheses. *The Annals of Mathematical Statistics*.
