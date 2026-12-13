import itertools
import numpy as np
import pandas as pd


def assign_risk_deciles(values) :
    ranks = pd.Series(values).rank(method = 'first')
    return pd.qcut(ranks, 10, labels = False).to_numpy() + 1


def _partitions(n, max_groups, min_size) :
    boundaries = list(range(min_size, n - min_size + 1))
    yield [(0, n)]
    for groups in range(2, max_groups + 1) :
        for cuts in itertools.combinations(boundaries, groups - 1) :
            points = (0,) + cuts + (n,)
            spans = [(points[i], points[i + 1]) for i in range(len(points) - 1)]
            if all(end - start >= min_size for start, end in spans) :
                yield spans


def contiguous_effect_segmentation(effects, max_groups = 5, min_deciles_per_group = 2) :
    values = np.asarray(effects, dtype = float)
    n = len(values)
    if n < 2 * min_deciles_per_group :
        raise ValueError('Not enough ordered effects for the requested minimum group size')

    best = None
    for spans in _partitions(n, max_groups, min_deciles_per_group) :
        fitted = np.empty(n, dtype = float)
        means = []
        for start, end in spans :
            mean = float(values[start:end].mean())
            fitted[start:end] = mean
            means.append(mean)
        rss = float(np.sum((values - fitted) ** 2))
        rss_safe = max(rss, np.finfo(float).tiny)
        k = len(spans)
        objective = float(n * np.log(rss_safe / n) + (2 * k - 1) * np.log(n))
        candidate = {
            'groups' : [(start + 1, end) for start, end in spans],
            'means' : means,
            'rss' : rss,
            'objective' : objective
        }
        if best is None or candidate['objective'] < best['objective'] :
            best = candidate
    return best
