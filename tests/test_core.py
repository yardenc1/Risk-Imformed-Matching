import numpy as np
import pandas as pd
from risk_informed_matching import assign_risk_deciles, average_treatment_effect_on_treated, contiguous_effect_segmentation, fit_surrogate_regressor, joint_caliper_match, joint_nn_match, joint_stratified_match


def _score_frame() :
    return pd.DataFrame({
        'treatment' : [1, 1, 0, 0, 0],
        'propensity_score' : [0.40, 0.70, 0.41, 0.69, 0.10],
        'prognostic_score' : [0.20, 0.60, 0.21, 0.61, 0.90],
        'outcome' : [1, 0, 0, 1, 1]
    })


def test_joint_caliper_match_without_replacement() :
    frame = _score_frame()
    pairs = joint_caliper_match(frame, caliper = 0.03, replace = False, random_state = 1)
    assert len(pairs) == 2
    assert pairs['control_index'].nunique() == 2


def test_joint_nn_match_without_replacement() :
    frame = _score_frame()
    pairs = joint_nn_match(frame, replace = False)
    assert len(pairs) == 2
    assert pairs['control_index'].nunique() == 2


def test_stratified_match() :
    frame = _score_frame()
    frame['risk_stratum'] = [1, 2, 1, 2, 3]
    frame['propensity_stratum'] = [1, 2, 1, 2, 1]
    frame['month'] = [1, 1, 1, 1, 1]
    pairs = joint_stratified_match(frame, exact_cols = ['month'], random_state = 1)
    assert len(pairs) == 2


def test_att() :
    frame = _score_frame()
    pairs = joint_caliper_match(frame, caliper = 0.03, replace = False, random_state = 1)
    value = average_treatment_effect_on_treated(frame, pairs, 'outcome')
    assert np.isfinite(value)


def test_risk_deciles() :
    values = np.arange(100)
    deciles = assign_risk_deciles(values)
    assert set(deciles) == set(range(1, 11))


def test_segmentation() :
    effects = [-3.5, -2.5, 2.0, 2.8, 3.2, 3.8, 7.2, 7.5, 8.1, 8.4]
    result = contiguous_effect_segmentation(effects)
    assert len(result['groups']) >= 2
    assert result['groups'][0][0] == 1
    assert result['groups'][-1][1] == 10


def test_surrogate_regressor() :
    x = np.arange(100, dtype = float).reshape(-1, 1)
    predictions = 0.25 * x[:, 0]
    tree, fidelity = fit_surrogate_regressor(x, predictions, max_depth = 4, min_samples_leaf = 5, random_state = 1)
    assert tree.get_depth() <= 4
    assert fidelity['r2'] > 0.95
    assert fidelity['mae'] >= 0
