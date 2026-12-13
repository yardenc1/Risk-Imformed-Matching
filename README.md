# Risk-Informed Matching

Minimal open-source implementation of the methodology described in:

> **Beyond Average Treatment Effects: Joint Prognostic and Propensity Score Matching for Evaluating Intervention Effectiveness and Safety in Electronic Health Records**

The repository follows the same five-step flow used in the paper.

## 1. Prognostic risk modeling

Estimate the untreated outcome:

```text
r_i = E(Y_i | X_i, A_i = 0)
```

The prognostic model is trained using untreated participants only.

## 2. Propensity score estimation

Estimate the probability of treatment:

```text
e_i = P(A_i = 1 | X_i)
```

The treatment model uses pretreatment covariates from treated and untreated participants.

## 3. Joint score matching

Match treated participants to controls using both scores.

Continuous caliper:

```text
max(|e_i - e_j|, |r_i - r_j|) <= delta
```

Two-dimensional nearest neighbor:

```text
z_i = [standardized logit(e_i), standardized r_i]
```

The package also supports joint stratified matching for settings with exact calendar-time or clinical constraints.

## 4. Risk-group optimization

Order matched treated participants by prognostic risk, form deciles, and estimate treatment effects along the risk spectrum.

Exploratory contiguous segmentation selects the partition minimizing:

```text
n * ln(RSS / n) + (2K - 1) * ln(n)
```

where `n` is the number of ordered risk bins and `K` is the number of contiguous groups.

Outcome-informed boundaries are exploratory unless validated independently.

## 5. Post hoc explainability

Fit a shallow surrogate decision tree to the full prognostic-model predictions:

```text
surrogate target = prognostic score
```

The default implementation uses a maximum depth of 4 and reports fidelity with R-squared and mean absolute error.

The surrogate is for interpretation only. It is not used for matching or treatment-effect estimation.

## IHDP reproducibility

`notebooks/ihdp_reproducibility.ipynb` reproduces the public IHDP benchmark across 100 outcome realizations and compares:

- PS only
- Risk only
- direct covariates
- Joint PS + Risk

The notebook follows the same five numbered steps.

## Installation

External users do not need a GitHub account, Git, or repository access. Install directly from the public repository archive:

```bash
pip install https://github.com/yardenc1/Risk-Imformed-Matching/archive/refs/heads/main.zip
```

For the IHDP notebook dependencies:

```bash
pip install xgboost matplotlib tqdm
```

In Jupyter:

```python
%pip install https://github.com/yardenc1/Risk-Imformed-Matching/archive/refs/heads/main.zip
%pip install xgboost matplotlib tqdm
```

Then restart the kernel and import the package.

## Minimal repository structure

```text
risk_informed_matching/
    step1_prognostic.py
    step2_propensity.py
    step3_matching.py
    step4_risk_groups.py
    step5_explainability.py
notebooks/
    ihdp_reproducibility.ipynb
tests/
    test_core.py
```

No private Clalit Health Services data are distributed in this repository.

## License

MIT
