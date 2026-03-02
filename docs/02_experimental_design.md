# Experimental Design

## The Randomization Unit Problem

Before you write a single line of analysis code, you need to answer: **what is the unit of randomization?**

This is the most consequential design decision in your experiment.

### User-Level Randomization
Assign each user to either control or treatment for the duration of the experiment.

**Pros**: Simple, eliminates within-user carryover, natural for most product features.
**Cons**: Doesn't handle network effects (if users interact with each other).

**Examples**: Button color, recommendation algorithm changes, pricing page layout.

### Session-Level Randomization
Assign each session randomly. A user may see control in one session and treatment in another.

**When it makes sense**: Features where no carryover is possible (e.g., pure UI presentation with no memory).
**When it's dangerous**: Almost everywhere else. Users notice inconsistency, and you contaminate your own experiment.

**Netflix warning**: Do not randomize at the session level for anything that affects user expectations or creates lasting mental models.

### Page-Level / Request-Level Randomization
Assign randomly per page load.

**Rarely appropriate**. Creates inconsistent experiences and violates the Stable Unit Treatment Value Assumption (SUTVA).

---

## SUTVA: The Core Assumption Nobody Talks About

The **Stable Unit Treatment Value Assumption** requires:
1. The treatment assigned to unit i does not affect the outcomes of unit j (no interference)
2. There is only one version of each treatment (no hidden variation)

**When SUTVA is violated, your experiment is invalid.**

### Social Network Interference (LinkedIn, Twitter, Facebook)
If you change the feed algorithm for 50% of users, the control group still sees content from treated users. Their feed changes too, contaminating the control.

**LinkedIn's solution (Xu et al., 2015)**: Ego-cluster randomization — treat all users in a connected cluster together. Keeps the interference within experimental groups rather than across them.

### Two-Sided Marketplace Interference (Airbnb, Uber, DoorDash)
If you change pricing for 50% of riders (Uber), treated riders see different driver availability (because drivers respond to surge pricing), which affects what control riders see too.

**Airbnb's solution**: Switchback experiments — alternate treatment and control across time periods rather than users.

---

## Sample Size Calculation

This is the single most underinvested step in most experimentation programs.

### For Proportions (Z-test)

Given:
- α: significance level (typically 0.05)
- power = 1 - β (typically 0.80)
- p_baseline: baseline conversion rate
- MDE: minimum detectable effect (relative or absolute)

```
z_α = 1.96     (for α = 0.05, two-tailed)
z_β = 0.84     (for power = 0.80)

δ = MDE (absolute difference in proportions)
p_pooled = p_baseline + δ/2

n_per_group = (z_α + z_β)² * 2 * p_pooled * (1 - p_pooled) / δ²
```

### For Continuous Metrics (t-test)

```
n_per_group = 2 * (z_α + z_β)² * σ² / δ²
```

Where σ is the within-group standard deviation and δ is the minimum detectable effect.

### How to Choose MDE

The MDE is not a statistical choice — it's a business choice. Ask:
1. What's the smallest effect that would change our roadmap decision?
2. What's the smallest effect that would justify the engineering cost?
3. Given our traffic, what MDE can we realistically detect in a 2-4 week window?

**Anti-pattern**: Setting MDE to match available sample size. This is circular reasoning. If your traffic can only detect a 10% lift but a 2% lift would change your decision, you need to either run longer, increase traffic, or use variance reduction techniques (CUPED).

---

## Guardrail Metrics

Never optimize a single metric without watching guardrail metrics.

### Primary Metric
What you're trying to move. Must be:
- Directly tied to the hypothesis
- Measurable within your experiment window
- Sensitive enough to detect the expected effect

### Guardrail Metrics
What you're monitoring to prevent regressions. Examples:

| Primary Metric | Guardrail Metrics |
|----------------|-------------------|
| Click-through rate | Session duration, pages per session, satisfaction |
| Revenue per user | Retention rate, support tickets, NPS |
| Engagement (likes, comments) | Quality signals, user reports, session time |
| Page load time | Error rate, conversion rate |

**The guardrail principle**: A test that wins on the primary metric but loses on a guardrail should NOT be shipped unless there's a clear business reason to accept that tradeoff.

**LinkedIn case study**: Engagement metrics (likes, shares) can be gamed by showing more provocative content. Netflix learned this lesson with autoplay — it increased sessions but decreased satisfaction. Both companies now maintain strict guardrail metrics on quality.

---

## Experiment Duration

### Minimum Duration

Never run an experiment for less than one full business cycle (usually one week, minimum). User behavior differs dramatically by:
- Day of week (weekday vs. weekend)
- Time of day
- Paycheck cycles (consumer spending patterns)

**Rule of thumb**: Run for at least 2 weeks, regardless of when you hit your target sample size.

### Novelty Effects

When you launch a new feature, early adopters use it more than the eventual average user will. This creates an inflated short-term effect that decays over time.

**Detection**: Plot your metric over time by cohort join date. If newer cohorts show a smaller effect, you have a novelty effect.

**Mitigation**:
1. Run experiments longer (4-6 weeks)
2. Analyze by user cohort
3. Separate new users from returning users in your analysis

### Primacy Effects

The opposite of novelty — users initially resist change (they're habituated to the old UI) but warm up over time. Common with navigation changes.

**Detection**: Same cohort analysis — if newer cohorts show larger effects, you have primacy effects.

---

## A/A Tests

Run an A/A test before your A/B test to validate your infrastructure. Randomly split users into two identical groups and verify:
1. Your randomization is working (groups should be balanced on all pre-experiment covariates)
2. Your p-value distribution is uniform under H₀ (sample uniformly from 0-1)
3. Your false positive rate is actually at α

If your A/A test shows a statistically significant difference, your experiment infrastructure is broken. Fix it before running any A/B tests.

---

## Stratified Randomization

For small experiments (< 10k users per group), pure random assignment can create imbalanced groups by chance. Stratified randomization pre-balances on key covariates:

1. Define strata (e.g., mobile vs. desktop, new vs. returning users)
2. Assign treatment within each stratum
3. This guarantees balance on the stratification variables

At scale (> 100k users per group), stratification is rarely necessary — central limit theorem ensures balance.

---

## References

- Xu, Y., Chen, N., Fernandez, A., Sinno, O., & Bhasin, A. (2015). From Infrastructure to Culture: A/B Testing Challenges in Large Scale Social Networks. *KDD 2015*. — LinkedIn's approach to network effects.
- Kohavi, R., Longbotham, R., Sommerfield, D., & Henne, R. (2009). Controlled Experiments on the Web: Survey and Practical Guide. *Data Mining and Knowledge Discovery*.
- Imbens, G. W., & Rubin, D. B. (2015). *Causal Inference for Statistics, Social, and Biomedical Sciences*. Cambridge University Press.
