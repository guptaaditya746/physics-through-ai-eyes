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
    """Score one positive ground-truth scalar; return None if either value is unusable.

    `score_rows` turns a missing or zero prediction into a score of 0, as the official
    evaluator does."""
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
        prediction = _number(row.get("parsed_value"))
        category = str(row.get("category", "")).upper()
        is_invalid = prediction is None or prediction == 0
        if is_invalid:
            invalid += 1
        # The official evaluator keeps blank, non-numeric and zero predictions in the
        # category mean with a score of 0, so they must not be dropped here. Rows whose
        # ground truth is missing or not positive are skipped, as in the official code.
        target = _number(row.get("ground_truth_posterior"))
        if target is None or target <= 0:
            score = None
        else:
            score = 0.0 if is_invalid else row_mra(prediction, target)
        if score is not None and category in grouped:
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


def score_csvs(predictions_path, labels_path):
    """Join prediction and validation CSVs by their first-column item identifier."""
    import csv
    from pathlib import Path

    def read(path):
        with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise ValueError(f"CSV has no header: {path}")
            id_column = reader.fieldnames[0]
            rows = list(reader)
        mapping = {}
        for row in rows:
            key = str(row.get(id_column, "")).strip()
            if not key or key in mapping:
                raise ValueError(f"Missing or duplicate identifier in {path}")
            mapping[key] = row
        return mapping

    predictions = read(predictions_path)
    labels = read(labels_path)
    if set(predictions) != set(labels):
        raise ValueError("Prediction and validation CSVs must contain the same item identifiers")
    rows = []
    for key, prediction in predictions.items():
        label = labels[key]
        inference_type = str(prediction.get("inference_type", "")).strip().upper()
        video_type = str(prediction.get("video_type", "")).strip().upper()
        category = (inference_type[:1] + video_type[1:2]) if len(inference_type) >= 1 and len(video_type) >= 2 else ""
        rows.append({
            "parsed_value": prediction.get("parsed_value"),
            "ground_truth_posterior": label.get("ground_truth_posterior"),
            "category": category,
        })
    return score_rows(rows)
