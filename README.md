# Risk-Informed Matching

Open-source reference implementation of **joint prognostic and propensity score matching** for observational treatment-effect estimation.

The framework represents each participant with two complementary scores:

- **Prognostic score**: expected untreated outcome, `r_i = E(Y_i | X_i, A_i = 0)`
- **Propensity score**: probability of treatment, `e_i = P(A_i = 1 | X_i)`

Matching then requires treated and untreated participants to be comparable on both treatment-selection propensity and baseline prognosis.

This repository accompanies the methodology paper:

> **Beyond Average Treatment Effects: Joint Prognostic and Propensity Score Matching for Evaluating Intervention Effectiveness and Safety in Electronic Health Records**

## Why two scores?

Propensity-score similarity does not guarantee prognostic similarity in finite samples. Two participants can have nearly identical probabilities of receiving treatment while having very different untreated outcome risks. Risk-Informed Matching explicitly preserves both dimensions.

## Core workflow

1. Fit a prognostic model using untreated participants.
2. Estimate treatment propensity from pretreatment covariates.
3. Match treated participants to controls using both scores.
4. Estimate treatment effects overall and across ordered prognostic-risk groups.
5. Optionally summarize decile-specific effects with contiguous risk-ordered segmentation.
6. Optionally fit a shallow post hoc surrogate tree to the prognostic-model predictions for interpretability.

## Supported matching strategies

### Joint caliper matching

A treated participant `i` and control `j` are eligible when:

```text
max(|e_i - e_j|, |r_i - r_j|) <= delta
```

### Two-dimensional nearest-neighbor matching

Participants are represented as:

```text
z_i = [standardized logit(e_i), standardized r_i]
```

and the nearest eligible untreated participant is selected in the two-dimensional score space.

### Joint stratified matching

Participants are assigned to risk and propensity strata and can be matched only within the same joint stratum, with optional exact constraints such as calendar month or age group.

## Post hoc surrogate interpretation

For global interpretability, a shallow decision tree can be trained to mimic the full prognostic model:

```text
surrogate target = prognostic model prediction
```

The default public implementation uses at most four decision levels and reports fidelity using R-squared and mean absolute error. The surrogate is **not** used for matching or causal estimation.

## Installation

```bash
git clone https://github.com/yardenc1/Risk-Imformed-Matching.git
cd Risk-Imformed-Matching
pip install -e .
```

For development:

```bash
pip install -e '.[dev]'
pytest
```

For the IHDP benchmark notebook:

```bash
pip install -e '.[benchmarks]'
```

## Minimal example

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from risk_informed_matching import average_treatment_effect_on_treated, estimate_scores, joint_nn_match

rng = np.random.default_rng(42)
n = 2000
x1 = rng.normal(size = n)
x2 = rng.normal(size = n)
treatment_prob = 1 / (1 + np.exp(-(0.8 * x1 - 0.5 * x2)))
treatment = rng.binomial(1, treatment_prob)
baseline_prob = 1 / (1 + np.exp(-(-1.8 + 0.9 * x1 + 0.8 * x2)))
outcome = rng.binomial(1, np.clip(baseline_prob - 0.05 * treatment, 0.001, 0.999))

data = pd.DataFrame({
    'x1' : x1,
    'x2' : x2,
    'treatment' : treatment,
    'outcome' : outcome
})

scores = estimate_scores(
    data = data,
    covariates = ['x1', 'x2'],
    treatment_col = 'treatment',
    outcome_col = 'outcome',
    prognostic_model = HistGradientBoostingClassifier(random_state = 42),
    propensity_model = HistGradientBoostingClassifier(random_state = 42)
)

pairs = joint_nn_match(scores = scores, replace = False)
att = average_treatment_effect_on_treated(data = scores, pairs = pairs, outcome_col = 'outcome')
print(att)
```

## Reproducibility

`notebooks/ihdp_reproducibility.ipynb` downloads the public 100-realization IHDP benchmark at runtime, verifies SHA-256 checksums, and compares:

- PS only
- Risk only
- direct covariates
- Joint PS + Risk

It also reproduces prognostic-risk decile summaries and fits a four-level post hoc surrogate tree to the XGBoost prognostic score.

The IHDP data are not redistributed in this repository.

## Repository structure

```text
risk_informed_matching/
    __init__.py
    scores.py
    matching.py
    effects.py
    grouping.py
    surrogate.py
notebooks/
    ihdp_reproducibility.ipynb
examples/
    synthetic_demo.py
tests/
    test_core.py
docs/
    methodology.md
```

## Design principles

- Use pretreatment information only.
- Train prognostic models using untreated outcomes.
- Keep propensity and prognostic scores as distinct coordinates.
- Make matching rules explicit and reproducible.
- Report the retained treated population after matching.
- Keep surrogate models post hoc and separate from causal estimation.
- Treat outcome-informed risk-group segmentation as exploratory unless independently validated.
- Evaluate balance, overlap, estimation error and uncertainty, not only point estimates.

## Data

No private Clalit Health Services data are distributed in this repository. The package operates on user-supplied tabular data. Public benchmark data are downloaded from their upstream source at runtime.

## Citation

Citation metadata are provided in `CITATION.cff`. Please cite the associated methodology paper when using this framework in academic work.

## License

MIT License. See `LICENSE`.
