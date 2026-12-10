"""Independent implementation of QuantiPhy's published Mean Relative Accuracy metric.

See the official benchmark evaluator for the canonical protocol and category rules:
https://github.com/PaulineLi/QuantiPhy/blob/main/evaluator.py
"""
from math import isfinite

THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
CATEGORIES = ("S2", "D2", "S3", "D3")


def _number(value):
    if value is None or value == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if isfinite(result) else None


def row_mra(prediction, target):
    """Score one positive ground-truth scalar; return None for invalid submissions."""
    predicted = _number(prediction)
    actual = _number(target)
    if predicted is None or actual is None or actual == 0 or predicted == 0:
        return None
    predicted = abs(predicted)
    relative_error = abs(predicted - actual) / actual
    return sum(relative_error < (1.0 - theta) for theta in THRESHOLDS) / len(THRESHOLDS)


def score_rows(rows):
    """Return row scores, invalid rate, category means, and the equal-category MRA.

    Each row needs parsed_value, ground_truth_posterior, and category. Prediction
    zero and missing/malformed predictions count as invalid as in the benchmark scorer.
    """
    rows = list(rows)
    if not rows:
        raise ValueError("At least one prediction row is required")
    per_row = []
    grouped = {category: [] for category in CATEGORIES}
    invalid = 0
    for index, row in enumerate(rows):
        value = row.get("parsed_value")
        score = row_mra(value, row.get("ground_truth_posterior"))
        category = str(row.get("category", "")).upper()
        if score is None:
            invalid += 1
        elif category in grouped:
            grouped[category].append(score)
        per_row.append({"row_index": index, "category": category, "mra": score})
    by_category = {
        category: (sum(scores) / len(scores) if scores else None)
        for category, scores in grouped.items()
    }
    present = [value for value in by_category.values() if value is not None]
    average = sum(present) / len(CATEGORIES) if len(present) == len(CATEGORIES) else None
    return {
        "n": len(rows),
        "invalid_count": invalid,
        "invalid_fraction": invalid / len(rows),
        "mra_by_category": by_category,
        "mra_average": average,
        "rows": per_row,
        "warning": "Use the official evaluator for leaderboard submissions; this module is a readable learning implementation.",
    }
