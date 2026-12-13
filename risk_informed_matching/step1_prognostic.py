import numpy as np
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.tree import DecisionTreeRegressor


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


def fit_surrogate_tree(X, prognostic_score, max_depth = 4, min_samples_leaf = 20, random_state = 42) :
    target = np.asarray(prognostic_score, dtype = float)
    tree = DecisionTreeRegressor(
        max_depth = max_depth,
        min_samples_leaf = min_samples_leaf,
        random_state = random_state
    )
    tree.fit(X, target)
    prediction = tree.predict(X)

    fidelity = {
        'r2' : float(r2_score(target, prediction)),
        'mae' : float(mean_absolute_error(target, prediction)),
        'tree_depth' : int(tree.get_depth()),
        'terminal_leaves' : int(tree.get_n_leaves())
    }
    return tree, fidelity
