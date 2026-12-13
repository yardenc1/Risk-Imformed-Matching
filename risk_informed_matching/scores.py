import numpy as np
import pandas as pd
from sklearn.base import clone


def _positive_class_prediction(model, x) :
    if hasattr(model, 'predict_proba') :
        return model.predict_proba(x)[:, 1]
    prediction = model.predict(x)
    return np.asarray(prediction, dtype = float)


def estimate_scores(data, covariates, treatment_col, outcome_col, prognostic_model, propensity_model) :
    required = list(covariates) + [treatment_col, outcome_col]
    missing = [column for column in required if column not in data.columns]
    if missing :
        raise ValueError(f'Missing required columns: {missing}')

    frame = data.copy()
    x = frame[covariates]
    treatment = frame[treatment_col].to_numpy()
    untreated_mask = treatment == 0
    if untreated_mask.sum() == 0 :
        raise ValueError('At least one untreated participant is required to fit the prognostic model')

    fitted_prognostic = clone(prognostic_model)
    fitted_propensity = clone(propensity_model)
    fitted_prognostic.fit(x.loc[untreated_mask], frame.loc[untreated_mask, outcome_col])
    fitted_propensity.fit(x, frame[treatment_col])

    frame['prognostic_score'] = _positive_class_prediction(fitted_prognostic, x)
    frame['propensity_score'] = _positive_class_prediction(fitted_propensity, x)
    return frame
