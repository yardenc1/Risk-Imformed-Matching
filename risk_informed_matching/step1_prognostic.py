import numpy as np
from sklearn.base import clone


def fit_prognostic_score(data, covariates, treatment_col, outcome_col, model) :
    untreated = data[treatment_col] == 0
    if untreated.sum() == 0 :
        raise ValueError('At least one untreated participant is required')

    fitted = clone(model)
    fitted.fit(data.loc[untreated, covariates], data.loc[untreated, outcome_col])

    x = data[covariates]
    if hasattr(fitted, 'predict_proba') :
        score = fitted.predict_proba(x)[:, 1]
    else :
        score = fitted.predict(x)

    return fitted, np.asarray(score, dtype = float)
