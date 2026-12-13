import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from risk_informed_matching import average_treatment_effect_on_treated, estimate_scores, joint_nn_match


def main() :
    rng = np.random.default_rng(42)
    n = 5000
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
    print(f'Matched pairs: {len(pairs)}')
    print(f'Estimated ATT: {att:.4f}')


if __name__ == '__main__' :
    main()
