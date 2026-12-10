"""Kedro wrapper for the official-style validation metric."""
from .mra import score_rows


def evaluate_predictions(rows):
    return score_rows(rows)
