# Tech Company Case Studies in Experimentation

## Netflix: Thumbnail Personalization

### The Problem
Netflix thumbnails are the first thing users see for any title. A better thumbnail can make the difference between watching and scrolling past. But "better" is subjective and user-specific.

### The Experiment Design
Netflix ran a multi-armed bandit over thumbnail variants (artwork showing different characters, scenes, moods) rather than a classical A/B test. Why? They were running this continuously across thousands of titles — inference on each individual title would require too many resources. Optimization was the goal.

They used a contextual bandit: the thumbnail shown depends on the user's history and preferences, not just random assignment.

### Key Findings (Chandrashekar et al., Netflix Tech Blog, 2017)
- Personalized thumbnails increased title engagement by up to **20%** for some titles
- The optimal thumbnail was different for different user segments
- Classic romance artwork performed better for users with romance viewing history; action scenes for action viewers

### Statistical Approach
- Thompson Sampling with Beta priors per (user context, thumbnail) pair
- CUPED variance reduction using prior-week view rates as covariate
- Holdout groups to validate long-run effect (preventing novelty effects from contaminating the learning)

### Lesson
When the goal is continuous optimization across many variants with no need for a single causal estimate, bandits outperform classical A/B testing. The key is having a stable reward signal (plays, completion rate) that can be measured quickly.

---

## LinkedIn: Feed Algorithm with Network Effects

### The Problem
LinkedIn's feed algorithm change affected what 400M+ users saw. Naively, you can't randomize users to control/treatment because network effects mean treated users affect control users' feeds (through content creation, engagement, and the algorithm's response to that engagement).

### The Solution: Ego-Cluster Randomization
(Xu et al., 2015)

Instead of randomizing individual users, LinkedIn randomized **ego-clusters**: a user ("ego") plus all their first-degree connections ("alters"). The entire cluster receives the same treatment.

This eliminates cross-contamination because all interactions between treated users stay within the treatment group.

**Cost**: Ego-clusters overlap (user A is in user B's cluster and vice versa). LinkedIn developed a clustering algorithm that minimized overlap while maintaining clusters of reasonable size.

### Statistical Adjustments
The observations within each cluster are not independent (users influence each other). Standard error calculation must account for within-cluster correlation. LinkedIn used cluster-robust standard errors.

### Key Result
The un-clustered experiment showed a significant positive effect on engagement. The cluster-randomized experiment showed a much smaller, non-significant effect. The naive experiment had a bias of approximately 2x, attributable to network interference.

**Lesson**: Social network interference is real and large. Ignoring it produces dramatically inflated estimates.

---

## Airbnb: Pricing Page Layout

### The Problem
Airbnb's pricing page shows hosts how to price their listings. They wanted to test a new layout that surfaced price recommendations more prominently.

### The Complication: Two-Sided Marketplace
Airbnb is a marketplace. If the treatment increases host pricing (by surfacing higher recommended prices), guest supply in a market decreases (fewer affordable listings), which hurts guest demand. You cannot evaluate a host-side change without accounting for the guest-side spillover.

### Airbnb's Approach (Farias et al., 2022)
Airbnb used **market-level randomization**: entire geographic markets were assigned to control or treatment. This keeps the two-sided effects self-contained within each market.

**Problem with market-level randomization**: You have far fewer units (markets) than users, dramatically reducing statistical power. Airbnb used CUPED aggressively, with market-level pre-experiment metrics as covariates, recovering ~40% of the lost power.

### Bayesian Decision Framework
For the primary question (should we ship?), Airbnb used a Bayesian model with an explicit loss function:
- Expected loss from incorrectly shipping a bad feature: weighted by revenue impact
- Expected loss from incorrectly rejecting a good feature: opportunity cost

This let them make a principled decision with less data than required for traditional significance — at the cost of accepting some risk.

### Lesson
Marketplace experiments require market-level randomization. Combine with CUPED and Bayesian decision-making to recover power.

---

## Uber: Surge Pricing Communication

### The Problem
Uber shows surge pricing multipliers to riders during peak demand. They wanted to test whether changing how the surge was communicated (multiplier like "2.4x" vs. upfront price like "$18.40 estimated fare") affected rider dropout rate and downstream retention.

### The Sequential Testing Approach
Rider dropout from surge is a high-frequency event that can be measured quickly. Uber used sequential testing (SPRT) to monitor the primary metric (trip completion during surge) continuously and stop as soon as evidence was sufficient.

This let them detect a large negative effect (rider dropout) within days rather than waiting for a pre-specified sample size — which mattered because a bad experiment could cost significant revenue in real-time.

### Key Findings
Upfront price communication reduced dropout during surge by **~15%**. Riders were more willing to accept a specific dollar amount than an abstract multiplier, even when the price was mathematically equivalent.

This is consistent with behavioral economics research: people are better at evaluating absolute prices than relative multipliers (Kahneman & Tversky, prospect theory framing effects).

### Long-Run Retention
Uber monitored a 90-day holdout group. Riders exposed to the upfront price format had **higher 90-day retention**, suggesting that transparency about pricing builds long-run trust — even if individual fares seem higher in the short term.

### Lesson
Sequential testing is valuable for high-frequency metrics where you can't afford to wait. Pair short-run experiments with long-run holdouts for retention metrics.

---

## Booking.com: Experimentation at Scale

### The Problem
Booking.com runs 1,000+ simultaneous experiments. At this scale, standard p < 0.05 testing is catastrophically wrong. If all 1,000 tests have zero effect, you'd expect **50 false positives** per batch — 50 "winning" features that do nothing.

### Multiple Testing Infrastructure
Booking.com uses **Benjamini-Hochberg FDR control** (Benjamini & Hochberg, 1995) rather than family-wise error rate (FWER) control. FDR control maintains that no more than q% of rejected hypotheses are false positives, rather than controlling the probability of any false positive at all.

At q = 5%:
- 1000 tests, 50 with real effects
- If all 50 real effects are detected: 53 total rejections
- Expected false positives: 0.05 * 53 = ~2.65
- Much more powerful than Bonferroni (which would need p < 0.00005)

### Test Quality Metrics
Booking.com tracks the false positive rate empirically by analyzing A/A tests:
- If their A/A test false positive rate matches their expected α, the system is calibrated
- Deviations indicate infrastructure problems (randomization bugs, metric bugs)

### Key Insight from Their Research (Veeraraghavan et al., 2022)
Only **23% of A/B tests at Booking.com show a statistically significant effect**. Their shipping criteria require significance on a primary metric. This means they reject ~77% of features — an uncomfortable but necessary fact of honest experimentation.

The companies that "win" more experiments are usually running underpowered tests and accepting false positives, not actually building better products.

---

## Microsoft: CUPED on the Bing Experimentation Platform

### The Problem
Bing runs hundreds of experiments on query-level outcomes. User behavior is highly heterogeneous — power users submit hundreds of queries per day, casual users submit a few per week. This variance makes it hard to detect small effects.

### CUPED Implementation
Deng et al. (2013) at Microsoft Research developed CUPED specifically to address this. For Bing:
- Outcome metric: clicks per query session
- CUPED covariate: same metric in the 2-week pre-experiment period

Pre-period clicks correlate at ρ ≈ 0.7-0.8 with experiment-period clicks.

Variance reduction: 1 - ρ² ≈ 44-51%

This halved the required sample size for most experiments. At scale, this means experiments that previously required 4 weeks now complete in 2 weeks — doubling their experimentation velocity.

### Lesson
Variance reduction is often more impactful than increasing sample size. Invest in collecting pre-experiment covariates and building CUPED into your experimentation platform.

---

## Common Themes Across Companies

1. **Infrastructure investment**: Every major tech company has built an internal experimentation platform. The ROI is enormous — experimentation velocity directly predicts product improvement rate.

2. **Sequential or always-valid testing**: All major tech companies have moved beyond fixed-sample tests for high-frequency metrics.

3. **CUPED or equivalent variance reduction**: Nearly universal at scale.

4. **Long-run holdouts**: The short-run experiment window misses retention effects. All companies with subscription products maintain holdout groups.

5. **Honest accounting of failures**: Approximately 70-80% of A/B tests at mature companies fail to show a significant positive effect. This is expected and healthy — it means the company is testing ambitious ideas rather than obvious wins.

---

## References

- Xu, Y., Chen, N., Fernandez, A., Sinno, O., & Bhasin, A. (2015). From Infrastructure to Culture: A/B Testing Challenges in Large Scale Social Networks. *KDD 2015*.
- Deng, A., Xu, Y., Kohavi, R., & Walker, T. (2013). Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data. *WSDM 2013*.
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing. *Journal of the Royal Statistical Society: Series B*.
- Chapelle, O., & Li, L. (2011). An Empirical Evaluation of Thompson Sampling. *NeurIPS 2011*.
