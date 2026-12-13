import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.tree import DecisionTreeRegressor


def fit_surrogate_regressor(X, model_predictions, max_depth = 4, min_samples_leaf = 20, random_state = 42) :
    predictions = np.asarray(model_predictions, dtype = float)
    if len(X) != len(predictions) :
        raise ValueError('X and model_predictions must contain the same number of rows')

    tree = DecisionTreeRegressor(
        max_depth = max_depth,
        min_samples_leaf = min_samples_leaf,
        random_state = random_state
    )
    tree.fit(X, predictions)
    surrogate_predictions = tree.predict(X)
    fidelity = {
        'r2' : float(r2_score(predictions, surrogate_predictions)),
        'mae' : float(mean_absolute_error(predictions, surrogate_predictions)),
        'tree_depth' : int(tree.get_depth()),
        'terminal_leaves' : int(tree.get_n_leaves())
    }
    return tree, fidelity
