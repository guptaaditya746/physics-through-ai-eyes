"""How sure are we about a difference between two settings, when questions share a video?

Both settings answer the same questions, so we first take the difference per question (paired).
Questions about one video are related: if the model misreads the scale of a clip, all its questions
suffer together. So the video, not the question, is the independent unit, and whole videos are resampled.
"""
import math

import numpy as np


def _strata(differences, categories, groups):
    """{category: (sum of differences per group, questions per group)}; no groups = every question alone."""
    differences = [float(d) for d in differences]
    groups = list(range(len(differences))) if groups is None else list(groups)
    categories = list(categories)
    if not differences or not len(differences) == len(categories) == len(groups):
        raise ValueError("need one category and one group per difference")
    table = {}
    for difference, category, group in zip(differences, categories, groups):
        cell = table.setdefault(category, {}).setdefault(group, [0.0, 0])
        cell[0] += difference
        cell[1] += 1
    return {c: (np.array([v[0] for v in cells.values()]), np.array([v[1] for v in cells.values()]))
            for c, cells in table.items()}


def mean_difference(differences, categories):
    """The average difference per category, then the plain average of the categories, as in the MRA average."""
    strata = _strata(differences, categories, None)
    return float(np.mean([sums.sum() / counts.sum() for sums, counts in strata.values()]))


def bootstrap_interval(differences, categories, groups=None, reps=10000, seed=0):
    """95% interval of `mean_difference`: (low, high, two-sided p).

    Inside each category, draw as many groups as there are, with replacement, and keep all questions
    of a drawn group. `groups` = the video of each question; None resamples single questions.
    """
    rng = np.random.default_rng(seed)
    draws = np.zeros(reps)
    strata = _strata(differences, categories, groups)
    for sums, counts in strata.values():
        pick = rng.integers(0, len(sums), size=(reps, len(sums)))
        draws += sums[pick].sum(axis=1) / counts[pick].sum(axis=1) / len(strata)
    low, high = np.quantile(draws, [0.025, 0.975])
    p = min(1.0, 2 * min((draws <= 0).mean(), (draws >= 0).mean()))
    return float(low), float(high), float(max(p, 1 / reps))


def few_groups_interval(differences, categories, groups):
    """A stricter 95% interval for few videos: between-video standard error times a Student t factor.

    With only a handful of groups per category the bootstrap is a little too narrow, because the groups
    we have vary less than the groups we could have had. Degrees of freedom: groups minus categories.
    """
    strata = _strata(differences, categories, groups)
    variance = 0.0
    for sums, counts in strata.values():
        k = len(sums)
        if k < 2:
            raise ValueError("need at least two groups per category")
        residual = sums - counts * sums.sum() / counts.sum()
        variance += k / (k - 1) * float((residual ** 2).sum()) / counts.sum() ** 2
    error = math.sqrt(variance) / len(strata)
    df = sum(len(sums) for sums, _ in strata.values()) - len(strata)
    z = 1.959964
    # Student t quantile as a series in 1/df (off by less than 0.003 from 5 degrees of freedom on)
    t = (z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)
         + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * df ** 3))
    middle = mean_difference(differences, categories)
    return middle - t * error, middle + t * error
