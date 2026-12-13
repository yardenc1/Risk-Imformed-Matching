import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def _pair_frame(pairs) :
    return pd.DataFrame(pairs, columns = ['treated_index', 'control_index', 'distance'])


def joint_caliper_match(data, treatment_col = 'treatment', propensity_col = 'propensity_score', prognostic_col = 'prognostic_score', caliper = 0.005, replace = False, random_state = 42) :
    treated = data.index[data[treatment_col] == 1].to_numpy()
    controls = data.index[data[treatment_col] == 0].to_numpy()
    available = set(controls.tolist())
    rng = np.random.default_rng(random_state)
    pairs = []

    for ti in treated :
        candidates = controls if replace else np.array([ci for ci in controls if ci in available])
        if len(candidates) == 0 :
            break

        e_diff = np.abs(data.loc[candidates, propensity_col].to_numpy() - data.loc[ti, propensity_col])
        r_diff = np.abs(data.loc[candidates, prognostic_col].to_numpy() - data.loc[ti, prognostic_col])
        distance = np.maximum(e_diff, r_diff)
        candidates = candidates[distance <= caliper]

        if len(candidates) == 0 :
            continue

        ci = rng.choice(candidates)
        pair_distance = max(
            abs(data.loc[ti, propensity_col] - data.loc[ci, propensity_col]),
            abs(data.loc[ti, prognostic_col] - data.loc[ci, prognostic_col])
        )
        pairs.append((ti, ci, float(pair_distance)))

        if not replace :
            available.remove(ci)

    return _pair_frame(pairs)


def joint_nn_match(data, treatment_col = 'treatment', propensity_col = 'propensity_score', prognostic_col = 'prognostic_score', replace = False) :
    treated = data.index[data[treatment_col] == 1].to_numpy()
    controls = data.index[data[treatment_col] == 0].to_numpy()
    ps = np.clip(data[propensity_col].to_numpy(dtype = float), 1e-8, 1 - 1e-8)
    logit_ps = np.log(ps / (1 - ps))
    z = StandardScaler().fit_transform(np.column_stack([logit_ps, data[prognostic_col].to_numpy(dtype = float)]))
    position = {index : i for i, index in enumerate(data.index)}
    available = set(controls.tolist())
    pairs = []

    for ti in treated :
        candidates = controls if replace else np.array([ci for ci in controls if ci in available])
        if len(candidates) == 0 :
            break

        ti_pos = position[ti]
        ci_pos = np.array([position[ci] for ci in candidates], dtype = int)
        distance = np.linalg.norm(z[ci_pos] - z[ti_pos], axis = 1)
        best = int(np.argmin(distance))
        ci = candidates[best]
        pairs.append((ti, ci, float(distance[best])))

        if not replace :
            available.remove(ci)

    return _pair_frame(pairs)


def joint_stratified_match(data, exact_cols, treatment_col = 'treatment', risk_stratum_col = 'risk_stratum', propensity_stratum_col = 'propensity_stratum', replace = False, random_state = 42) :
    treated = data[data[treatment_col] == 1]
    controls = data[data[treatment_col] == 0]
    available = set(controls.index.tolist())
    rng = np.random.default_rng(random_state)
    pairs = []

    group_cols = list(exact_cols) + [risk_stratum_col, propensity_stratum_col]

    for ti, row in treated.iterrows() :
        mask = np.ones(len(controls), dtype = bool)
        for column in group_cols :
            mask &= controls[column].to_numpy() == row[column]

        candidates = controls.index[mask].to_numpy()
        if not replace :
            candidates = np.array([ci for ci in candidates if ci in available])

        if len(candidates) == 0 :
            continue

        ci = rng.choice(candidates)
        pairs.append((ti, ci, 0.0))

        if not replace :
            available.remove(ci)

    return _pair_frame(pairs)


def matched_effect(data, pairs, outcome_col) :
    if len(pairs) == 0 :
        return np.nan

    treated = data.loc[pairs['treated_index'], outcome_col].to_numpy(dtype = float)
    controls = data.loc[pairs['control_index'], outcome_col].to_numpy(dtype = float)
    return float(np.mean(treated - controls))
