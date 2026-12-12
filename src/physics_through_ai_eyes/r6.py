"""R6 mechanism tests on QuantiPhy validation journals (PaulineLi annotations, CC BY 4.0).

No media or labels are redistributed; journals are read at run time. Own MRA, own conformal
code. Learning experiment, our own scorer, not official. Rules: cluster/NEXT_RUN_PLAN.md, "R6 lock".

shuffle     MRA drop when the 16 sampled frames are shuffled, derivative order >= 1 minus order 0
derivative  family MRA, order 0 minus order >= 1 (differentiation amplifies error)
conformal   80% split-conformal coverage, row-split calibration minus leave-family-out calibration
"""
from collections import defaultdict

import numpy as np

from .run3_analysis import load_journal, load_labels, mra

ALPHA = 0.2
SHUFFLED = "shuffle_ctx_f16_p262144"


def derivative_order(question):
    """0 for lengths/distances, 1 for speed or velocity, 2 for acceleration (from the question text)."""
    q = question.lower()
    if "acceleration" in q:
        return 2
    if "speed" in q or "velocity" in q:
        return 1
    return 0


def _questions(labels_path):
    import csv

    with open(labels_path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        first = reader.fieldnames[0]
        return {str(r[first]).strip(): r.get("question", "") for r in reader}


def _validated(labels, previous_or_out, name, truth):
    journal = load_journal(previous_or_out / "physics" / name / "predictions.journal.jsonl")
    if set(journal) != set(truth):
        raise ValueError(f"incomplete or mismatched journal {name}")
    return journal


def log_ratio(pred, y):
    try:
        pred = abs(float(pred))
    except (TypeError, ValueError):
        return np.nan
    return float(np.log(pred / y)) if np.isfinite(pred) and pred > 0 else np.nan


def conformal_coverage(residual, calib_mask, test_mask, alpha=ALPHA):
    """Coverage of |log(pred/truth)| <= q on test rows, q the split-conformal quantile of the
    calibration rows' |log ratio| (finite-sample rank ceil((n+1)(1-alpha))). Invalid predictions
    are never covered (infinite residual)."""
    scores = np.sort(residual[calib_mask])
    n = len(scores)
    rank = int(np.ceil((n + 1) * (1 - alpha)))
    q = np.inf if rank > n else scores[rank - 1]
    held = residual[test_mask]
    return float(np.mean((held <= q) & np.isfinite(held)))


def study(kind, out, labels, previous, **_):
    truth = load_labels(labels)
    if len(truth) != 158 or any(r["category"] not in ("S2", "D2", "S3", "D3") or not r["truth"] > 0
                                for r in truth.values()):
        raise ValueError("need 158 complete validation labels")
    questions = _questions(labels)
    keys = sorted(truth)
    base = _validated(labels, previous, "sweep_ctx_f16_p262144", truth)
    order = {k: derivative_order(questions.get(k, "")) for k in keys}
    family = {k: truth[k]["family"] for k in keys}
    families = sorted(set(family.values()))
    score = {k: mra(base[k].get("parsed_value"), truth[k]["truth"]) for k in keys}
    diagnostics = {}
    if kind in ("shuffle", "derivative"):
        if kind == "shuffle":
            shuffled = _validated(labels, out, SHUFFLED, truth)
            value = {k: score[k] - mra(shuffled[k].get("parsed_value"), truth[k]["truth"]) for k in keys}
            names, metric = ["Length questions", "Speed/accel."], "MRA drop when shuffled"
            # columns: [order 0, order >= 1]; effect = second minus first (direction +1)
            column = lambda k: int(order[k] >= 1)  # noqa: E731
            direction = 1
        else:
            value = score
            names, metric = ["Length questions", "Speed/accel."], "MRA"
            column = lambda k: int(order[k] >= 1)  # noqa: E731
            direction = -1  # order 0 minus order >= 1
        pairs = np.full((len(families), 2), np.nan)
        for f_index, f in enumerate(families):
            for c in (0, 1):
                v = [value[k] for k in keys if family[k] == f and column(k) == c]
                if v:
                    pairs[f_index, c] = np.mean(v)
        for o in (0, 1, 2):
            v = [value[k] for k in keys if order[k] == o]
            diagnostics[f"order {o}"] = {"n": len(v), "mean": float(np.mean(v)) if v else None}
        panel = {"title": f"{metric} by derivative order (all rows)", "xlabel": metric,
                 "labels": [f"order {o} (n = {diagnostics[f'order {o}']['n']})" for o in (0, 1, 2)],
                 "values": [diagnostics[f"order {o}"]["mean"] for o in (0, 1, 2)]}
        return dict(pairs=pairs, unit="families", direction=direction, names=names, metric=metric,
                    stratified=True, diagnostics=diagnostics, panel=panel,
                    context="QuantiPhy validation • base ctx f16 • equal family weights • "
                    + ("16 frames shuffled, timestamps kept" if kind == "shuffle" else "order from question text"))
    if kind != "conformal":
        raise ValueError(kind)
    residual = np.array([abs(log_ratio(base[k].get("parsed_value"), truth[k]["truth"])) for k in keys])
    residual = np.where(np.isfinite(residual), residual, np.inf)
    fam = np.array([family[k] for k in keys])
    rng = np.random.default_rng(746)
    pairs = []
    for f in families:
        test = fam == f
        lofo = conformal_coverage(residual, ~test, test)
        # row split: the calibration half is drawn from ALL other rows, so the family's own
        # siblings enter calibration (as a naive random split would allow); averaged over 50 splits
        others = np.arange(len(keys))
        cover = []
        for _ in range(50):
            calib = np.zeros(len(keys), bool)
            calib[rng.choice(others, size=len(keys) // 2, replace=False)] = True
            held = test & ~calib
            if held.any():
                cover.append(conformal_coverage(residual, calib, held))
        pairs.append([lofo, float(np.mean(cover)) if cover else np.nan])
    pairs = np.array(pairs)
    diagnostics = {"nominal": 1 - ALPHA, "row_split_mean": float(np.nanmean(pairs[:, 1])),
                   "leave_family_out_mean": float(np.nanmean(pairs[:, 0])),
                   "invalid_rows": int(np.isinf(residual).sum())}
    keep = np.isfinite(pairs).all(1)
    panel = {"title": "Mean coverage of a family's rows", "xlabel": "Coverage", "reference": 1 - ALPHA,
             "labels": ["Leave family out", "Row split (siblings in calibration)"],
             "values": [diagnostics["leave_family_out_mean"], diagnostics["row_split_mean"]]}
    return dict(pairs=pairs[keep], unit="families", direction=1, names=["Leave family out", "Row split"],
                metric="80% interval coverage", diagnostics=diagnostics, panel=panel,
                context="QuantiPhy validation • base ctx f16 • |log pred/truth| split conformal • 50 row splits")
