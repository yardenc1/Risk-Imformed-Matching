import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeRegressor

from risk_informed_matching import fit_prognostic_score, fit_propensity_score, fit_surrogate_tree, joint_caliper_match, optimize_contiguous_groups, risk_deciles


def test_steps_1_and_2_scores() :
    data = pd.DataFrame({
        'x1' : np.arange(20, dtype = float),
        'x2' : np.tile([0, 1], 10),
        'treatment' : np.tile([0, 1], 10),
        'outcome' : np.linspace(0, 1, 20)
    })

    _, risk = fit_prognostic_score(data, ['x1', 'x2'], 'treatment', 'outcome', DecisionTreeRegressor(max_depth = 2, random_state = 1))
    _, ps = fit_propensity_score(data, ['x1', 'x2'], 'treatment', LogisticRegression())

    assert len(risk) == len(data)
    assert len(ps) == len(data)


def test_step_1_surrogate() :
    x = np.arange(100, dtype = float).reshape(-1, 1)
    risk = 0.25 * x[:, 0]
    tree, fidelity = fit_surrogate_tree(x, risk, max_depth = 4, min_samples_leaf = 5, random_state = 1)

    assert tree.get_depth() <= 4
    assert fidelity['r2'] > 0.95


def test_step_3_joint_caliper() :
    data = pd.DataFrame({
        'treatment' : [1, 1, 0, 0, 0],
        'propensity_score' : [0.40, 0.70, 0.41, 0.69, 0.10],
        'prognostic_score' : [0.20, 0.60, 0.21, 0.61, 0.90]
    })

    pairs = joint_caliper_match(data, caliper = 0.03, replace = False, random_state = 1)

    assert len(pairs) == 2
    assert pairs['control_index'].nunique() == 2


def test_step_4_risk_groups() :
    deciles = risk_deciles(np.arange(100))
    segmentation = optimize_contiguous_groups([-3.5, -2.5, 2.0, 2.8, 3.2, 3.8, 7.2, 7.5, 8.1, 8.4])

    assert set(deciles) == set(range(1, 11))
    assert segmentation['groups'][0][0] == 1
    assert segmentation['groups'][-1][1] == 10
