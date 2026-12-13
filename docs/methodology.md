# Methodology

## 1. Two-score representation

For participant `i` with pretreatment covariates `X_i`, define the prognostic score as:

```text
r_i = m_0(X_i) = E(Y_i | X_i, A_i = 0)
```

and the propensity score as:

```text
e_i = P(A_i = 1 | X_i)
```

The prognostic score represents the expected untreated outcome. For binary outcomes it is an untreated event probability. For continuous outcomes it is the expected untreated outcome on the original scale.

## 2. Joint caliper matching

A treated participant `i` and untreated candidate `j` are eligible when:

```text
max(|e_i - e_j|, |r_i - r_j|) <= delta
```

This is an L-infinity constraint in the two-dimensional propensity-prognostic score space.

## 3. Two-dimensional nearest-neighbor matching

For nearest-neighbor matching, define:

```text
z_i = [standardized logit(e_i), standardized r_i]
```

and select:

```text
j*(i) = argmin_j ||z_i - z_j||_2
```

among eligible untreated controls. Matching can be performed without replacement.

## 4. Joint stratified matching

For discrete implementation, let `R(r_i)` denote a prognostic-risk stratum and `P(e_i)` a propensity-score stratum. Matching can additionally require exact agreement on design variables such as calendar month and age group.

For example:

```text
t_i = t_j
Age_i = Age_j
R(r_i) = R(r_j)
P(e_i) = P(e_j)
```

## 5. Risk-ordered treatment-effect segmentation

After primary risk groups are defined, decile-specific treatment effects can be summarized with an exploratory contiguous step model. For ten ordered deciles, candidate partitions contain contiguous groups with at least two deciles per group.

For each candidate partition, compute the residual sum of squares between decile-specific effects and their segment means. Select the partition minimizing:

```text
n * ln(RSS / n) + (2K - 1) * ln(n)
```

where `n = 10` and `K` is the number of groups. The penalty accounts for `K` group means and `K - 1` cut points.

Because observed treatment outcomes contribute directly to boundary selection, these segments should be treated as exploratory unless validated independently.

## 6. Post hoc surrogate interpretation

A shallow decision tree can be fitted after the prognostic model to provide a global approximation of the model's prediction function.

The surrogate target is the prognostic model prediction, not the observed outcome:

```text
surrogate target = r_i
```

The default implementation restricts the tree to at most four decision levels. Fidelity to the full prognostic model is quantified using R-squared and mean absolute error between the original prognostic predictions and the surrogate predictions.

The surrogate is interpretability-only. It is never used for matching, treatment-effect estimation, or replacement of the full prognostic model. Its thresholds should not be interpreted as causal or clinical decision thresholds without independent validation.

## 7. Estimands

For matched continuous outcomes, the average treatment effect among matched treated participants is:

```text
ATT = mean(Y_treated - Y_matched_control)
```

For binary outcomes, common summaries include risk difference and risk ratio. Vaccine effectiveness can be expressed as:

```text
VE = (1 - RR) * 100%
```

## 8. Study-specific implementation

The framework is deliberately implementation-agnostic. Different epidemiological settings may require different matching architectures:

- Continuous joint caliper matching for dense overlap.
- Exact or stratified matching for time-varying cohorts and operational constraints.
- Two-dimensional nearest-neighbor matching for benchmark comparisons.

The common element is preservation of both treatment-selection similarity and untreated-outcome similarity.
