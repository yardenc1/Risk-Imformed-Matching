import itertools
import numpy as np
import pandas as pd


def risk_deciles(prognostic_score) :
    ranks = pd.Series(prognostic_score).rank(method = 'first')
    return pd.qcut(ranks, 10, labels = False).to_numpy() + 1


def reporting_groups(deciles, low_end = 2, medium_end = 6) :
    return pd.cut(
        deciles,
        bins = [0, low_end, medium_end, 10],
        labels = ['Low', 'Medium', 'High'],
        include_lowest = True
    )


def optimize_contiguous_groups(decile_effects, max_groups = 5, min_deciles_per_group = 2) :
    effects = np.asarray(decile_effects, dtype = float)
    n = len(effects)
    best = None

    for k in range(1, max_groups + 1) :
        for cuts in itertools.combinations(range(min_deciles_per_group, n), k - 1) :
            points = (0,) + cuts + (n,)
            spans = [(points[i], points[i + 1]) for i in range(len(points) - 1)]

            if not all(end - start >= min_deciles_per_group for start, end in spans) :
                continue

            fitted = np.empty(n, dtype = float)
            means = []
            for start, end in spans :
                mean = float(effects[start:end].mean())
                fitted[start:end] = mean
                means.append(mean)

            rss = float(np.sum((effects - fitted) ** 2))
            rss_safe = max(rss, np.finfo(float).tiny)
            objective = float(n * np.log(rss_safe / n) + (2 * k - 1) * np.log(n))

            candidate = {
                'groups' : [(start + 1, end) for start, end in spans],
                'means' : means,
                'rss' : rss,
                'objective' : objective
            }

            if best is None or objective < best['objective'] :
                best = candidate

    return best
