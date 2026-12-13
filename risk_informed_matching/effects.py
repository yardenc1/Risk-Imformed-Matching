import numpy as np


def _paired_outcomes(data, pairs, outcome_col) :
    if len(pairs) == 0 :
        raise ValueError('No matched pairs were supplied')
    treated = data.loc[pairs['treated_index'], outcome_col].to_numpy(dtype = float)
    controls = data.loc[pairs['control_index'], outcome_col].to_numpy(dtype = float)
    return treated, controls


def average_treatment_effect_on_treated(data, pairs, outcome_col) :
    treated, controls = _paired_outcomes(data, pairs, outcome_col)
    return float(np.mean(treated - controls))


def risk_difference(data, pairs, outcome_col) :
    treated, controls = _paired_outcomes(data, pairs, outcome_col)
    return float(np.mean(treated) - np.mean(controls))


def risk_ratio(data, pairs, outcome_col, continuity = 0.0) :
    treated, controls = _paired_outcomes(data, pairs, outcome_col)
    treated_events = treated.sum() + continuity
    control_events = controls.sum() + continuity
    treated_n = len(treated) + 2 * continuity
    control_n = len(controls) + 2 * continuity
    control_risk = control_events / control_n
    if control_risk == 0 :
        return np.inf
    return float((treated_events / treated_n) / control_risk)
