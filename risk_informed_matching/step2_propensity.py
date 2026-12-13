import numpy as np
from sklearn.base import clone


def fit_propensity_score(data, covariates, treatment_col, model) :
    fitted = clone(model)
    fitted.fit(data[covariates], data[treatment_col])

    x = data[covariates]
    if hasattr(fitted, 'predict_proba') :
        score = fitted.predict_proba(x)[:, 1]
    else :
        score = fitted.predict(x)

    return fitted, np.asarray(score, dtype = float)
