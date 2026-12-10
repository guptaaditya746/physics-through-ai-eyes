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
    if predicted is None or actual is None or actual <= 0 or predicted == 0:
        return None
    relative_error = abs(abs(predicted) - actual) / actual
    return sum(relative_error < (1.0 - theta) for theta in THRESHOLDS) / len(THRESHOLDS)


def score_rows(rows):
    """Return row scores, invalid rate, category means, and the equal-category MRA."""
    rows = list(rows)
    if not rows:
        return {
            "n": 0,
            "invalid_count": 0,
            "invalid_fraction": None,
            "mra_by_category": {category: None for category in CATEGORIES},
            "mra_average": None,
            "rows": [],
            "warning": "Unscored: provide validation rows; do not score hidden labels.",
        }
    grouped = {category: [] for category in CATEGORIES}
    per_row, invalid = [], 0
    for index, row in enumerate(rows):
        score = row_mra(row.get("parsed_value"), row.get("ground_truth_posterior"))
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
    complete = all(value is not None for value in by_category.values())
    average = sum(by_category.values()) / len(CATEGORIES) if complete else None
    return {
        "n": len(rows),
        "invalid_count": invalid,
        "invalid_fraction": invalid / len(rows),
        "mra_by_category": by_category,
        "mra_average": average,
        "rows": per_row,
        "warning": "Use the official evaluator for leaderboard submissions; this module is a readable learning implementation.",
    }
