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


def plot_risk_segmentation(decile_effects, segmentation = None, title = 'IHDP', ax = None) :
    import matplotlib.pyplot as plt

    effects = np.asarray(decile_effects, dtype = float)
    if effects.ndim != 1 or len(effects) != 10 or not np.all(np.isfinite(effects)) :
        raise ValueError('decile_effects must contain ten finite values')

    if segmentation is None :
        segmentation = optimize_contiguous_groups(effects)

    if ax is None :
        _, ax = plt.subplots(figsize = (7, 4.5))

    x = np.arange(1, 11)
    ax.scatter(x, effects, color = '#263746', s = 32, zorder = 3)
    for (start, end), mean in zip(segmentation['groups'], segmentation['means']) :
        ax.hlines(mean, start - 0.5, end + 0.5, color = '#087f70', linewidth = 2.7, zorder = 2)

    for (_, end), _ in zip(segmentation['groups'][:-1], segmentation['groups'][1:]) :
        ax.axvline(end + 0.5, color = '#b0b7bc', linestyle = ':', linewidth = 1.5)

    ax.axhline(0, color = '#b38c7a', linewidth = 1)
    ax.set_xlim(0.5, 10.5)
    ax.set_xticks(x)
    ax.set_xlabel('Predicted risk decile')
    ax.set_ylabel('Effect (outcome units)')
    k = len(segmentation['groups'])
    ax.set_title(f'{title}  |  K = {k}', loc = 'left', fontweight = 'bold')
    return ax
