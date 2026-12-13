import numpy as np
import pandas as pd


def _validate_scores(scores, treatment_col, propensity_col, prognostic_col) :
    required = [treatment_col, propensity_col, prognostic_col]
    missing = [column for column in required if column not in scores.columns]
    if missing :
        raise ValueError(f'Missing required columns: {missing}')
    treated = scores.index[scores[treatment_col] == 1].to_numpy()
    controls = scores.index[scores[treatment_col] == 0].to_numpy()
    if len(treated) == 0 or len(controls) == 0 :
        raise ValueError('Both treated and untreated participants are required')
    return treated, controls


def _pairs_frame(pairs) :
    return pd.DataFrame(pairs, columns = ['treated_index', 'control_index', 'distance'])


def joint_caliper_match(scores, treatment_col = 'treatment', propensity_col = 'propensity_score', prognostic_col = 'prognostic_score', caliper = 0.005, replace = False, random_state = 42) :
    treated, controls = _validate_scores(scores, treatment_col, propensity_col, prognostic_col)
    rng = np.random.default_rng(random_state)
    available = set(controls.tolist())
    pairs = []

    for treated_index in treated :
        candidates = controls if replace else np.array(sorted(available), dtype = controls.dtype)
        if len(candidates) == 0 :
            break
        e_diff = np.abs(scores.loc[candidates, propensity_col].to_numpy() - scores.loc[treated_index, propensity_col])
        r_diff = np.abs(scores.loc[candidates, prognostic_col].to_numpy() - scores.loc[treated_index, prognostic_col])
        distance = np.maximum(e_diff, r_diff)
        eligible_mask = distance <= caliper
        eligible = candidates[eligible_mask]
        if len(eligible) == 0 :
            continue
        chosen = rng.choice(eligible)
        chosen_distance = float(max(
            abs(scores.loc[treated_index, propensity_col] - scores.loc[chosen, propensity_col]),
            abs(scores.loc[treated_index, prognostic_col] - scores.loc[chosen, prognostic_col])
        ))
        pairs.append((treated_index, chosen, chosen_distance))
        if not replace :
            available.remove(chosen)

    return _pairs_frame(pairs)


def joint_nn_match(scores, treatment_col = 'treatment', propensity_col = 'propensity_score', prognostic_col = 'prognostic_score', replace = False, caliper = None) :
    treated, controls = _validate_scores(scores, treatment_col, propensity_col, prognostic_col)
    propensity = np.clip(scores[propensity_col].to_numpy(dtype = float), 1e-8, 1 - 1e-8)
    logit = np.log(propensity / (1 - propensity))
    risk = scores[prognostic_col].to_numpy(dtype = float)
    logit_sd = logit.std(ddof = 0)
    risk_sd = risk.std(ddof = 0)
    logit_z = (logit - logit.mean()) / (logit_sd if logit_sd > 0 else 1.0)
    risk_z = (risk - risk.mean()) / (risk_sd if risk_sd > 0 else 1.0)
    positions = {index : position for position, index in enumerate(scores.index)}
    available = set(controls.tolist())
    pairs = []

    for treated_index in treated :
        candidates = controls if replace else np.array(sorted(available), dtype = controls.dtype)
        if len(candidates) == 0 :
            break
        ti = positions[treated_index]
        ci = np.array([positions[index] for index in candidates], dtype = int)
        distance = np.sqrt((logit_z[ci] - logit_z[ti]) ** 2 + (risk_z[ci] - risk_z[ti]) ** 2)
        if caliper is not None :
            keep = distance <= caliper
            candidates = candidates[keep]
            distance = distance[keep]
        if len(candidates) == 0 :
            continue
        best_position = int(np.argmin(distance))
        chosen = candidates[best_position]
        pairs.append((treated_index, chosen, float(distance[best_position])))
        if not replace :
            available.remove(chosen)

    return _pairs_frame(pairs)


def joint_stratified_match(scores, treatment_col = 'treatment', exact_cols = None, risk_stratum_col = 'risk_stratum', propensity_stratum_col = 'propensity_stratum', random_state = 42, replace = False) :
    exact_cols = [] if exact_cols is None else list(exact_cols)
    required = [treatment_col, risk_stratum_col, propensity_stratum_col] + exact_cols
    missing = [column for column in required if column not in scores.columns]
    if missing :
        raise ValueError(f'Missing required columns: {missing}')

    rng = np.random.default_rng(random_state)
    group_cols = exact_cols + [risk_stratum_col, propensity_stratum_col]
    treated = scores[scores[treatment_col] == 1]
    controls = scores[scores[treatment_col] == 0]
    available = set(controls.index.tolist())
    pairs = []

    for treated_index, row in treated.iterrows() :
        mask = np.ones(len(controls), dtype = bool)
        for column in group_cols :
            mask &= controls[column].to_numpy() == row[column]
        candidates = controls.index[mask].to_numpy()
        if not replace :
            candidates = np.array([index for index in candidates if index in available])
        if len(candidates) == 0 :
            continue
        chosen = rng.choice(candidates)
        pairs.append((treated_index, chosen, 0.0))
        if not replace :
            available.remove(chosen)

    return _pairs_frame(pairs)
