"""CPU analyses for run 3: output-scale calibration and sampled-answer aggregation.

    python -m physics_through_ai_eyes.run3_analysis calibrate --journal J.jsonl --labels L.csv --out O.json
    python -m physics_through_ai_eyes.run3_analysis samples   --journal J.jsonl --labels L.csv --out O.json

Calibration multiplies each prediction by a factor exp(c). Three variants are compared:
identity, one global factor, and one factor per category (S2, D2, S3, D3) shrunk toward
the global one. Factors and shrinkage are fitted on training folds only; folds are whole
video families, so no family is used to fit its own correction. The result is a paired
comparison with the identity on exactly the same rows, bootstrapped by family.
"""
import argparse
import csv
import json
import math
import random
from pathlib import Path

from .distill_set import video_family
from .mra import THRESHOLDS

CATEGORIES = ("S2", "D2", "S3", "D3")
GRID = [i / 100 for i in range(-150, 151)]  # log-factor grid, exp(-1.5) .. exp(1.5)
SHRINK = (0.0, 0.25, 0.5, 0.75, 1.0)


def mra(prediction, truth):
    """Row MRA as in `mra.row_mra`; missing, zero or non-finite predictions score 0."""
    if prediction is None or truth is None or truth <= 0:
        return 0.0
    try:
        prediction = float(prediction)
    except (TypeError, ValueError):
        return 0.0
    if prediction == 0 or not math.isfinite(prediction):
        return 0.0
    error = abs(abs(prediction) - truth) / truth
    return sum(error < (1.0 - t) for t in THRESHOLDS) / len(THRESHOLDS)


def load_labels(path):
    """{item_id: {"truth", "category", "family"}} from a CSV in the validation layout."""
    out = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        id_column = reader.fieldnames[0]
        for row in reader:
            try:
                truth = float(row["ground_truth_posterior"])
            except (KeyError, ValueError):
                continue
            category = (row.get("inference_type", "")[:1] + row.get("video_type", "")[1:2]).upper()
            out[str(row[id_column]).strip()] = {"truth": truth, "category": category,
                                                "family": video_family(row.get("video_id", ""))}
    return out


def load_journal(path):
    entries = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            entries[str(entry["item_id"])] = entry
    return entries


def _rows(journal, labels):
    rows = []
    for item_id, label in labels.items():
        entry = journal.get(item_id, {})
        rows.append({**label, "item_id": item_id, "pred": entry.get("parsed_value"),
                     "samples": entry.get("sample_values")})
    return rows


def macro_mra(rows, scores):
    by = {}
    for row, score in zip(rows, scores):
        by.setdefault(row["category"], []).append(score)
    means = [sum(v) / len(v) for c, v in by.items() if c in CATEGORIES and v]
    return sum(means) / len(means) if means else None


def _best_log_factor(rows):
    usable = [r for r in rows if r["pred"] not in (None, 0)]
    if not usable:
        return 0.0
    best, best_score = 0.0, -1.0
    for c in GRID:
        factor = math.exp(c)
        score = sum(mra(float(r["pred"]) * factor, r["truth"]) for r in usable)
        if score > best_score + 1e-12 or (abs(score - best_score) <= 1e-12 and abs(c) < abs(best)):
            best, best_score = c, score
    return best


def fit(rows, variant, shrink=1.0):
    """Return {category: log-factor}; per-category factors are shrunk toward the global one."""
    if variant == "identity":
        return {c: 0.0 for c in CATEGORIES}
    global_c = _best_log_factor(rows)
    if variant == "global":
        return {c: global_c for c in CATEGORIES}
    out = {}
    for c in CATEGORIES:
        own = _best_log_factor([r for r in rows if r["category"] == c])
        out[c] = global_c + shrink * (own - global_c)
    return out


def apply(rows, factors):
    return [mra(None if r["pred"] is None else float(r["pred"]) * math.exp(factors.get(r["category"], 0.0)),
                r["truth"]) for r in rows]


def _folds(rows, k, seed=0):
    families = sorted({r["family"] for r in rows})
    random.Random(seed).shuffle(families)
    return [set(families[i::k]) for i in range(k)]


def cross_validated(rows, variant, k=5, inner_k=4):
    """Out-of-fold row scores; for per_category the shrinkage is picked by inner family folds."""
    scores = [None] * len(rows)
    chosen = []
    for held in _folds(rows, k):
        train = [r for r in rows if r["family"] not in held]
        shrink = 1.0
        if variant == "per_category":
            best = (-1.0, 0.0)
            for s in SHRINK:
                inner_scores = []
                for inner in _folds(train, inner_k, seed=1):
                    fit_rows = [r for r in train if r["family"] not in inner]
                    test_rows = [r for r in train if r["family"] in inner]
                    inner_scores.append(sum(apply(test_rows, fit(fit_rows, variant, s))))
                total = sum(inner_scores)
                if total > best[0] + 1e-12:
                    best = (total, s)
            shrink = best[1]
        factors = fit(train, variant, shrink)
        chosen.append({"shrink": shrink, "log_factors": factors})
        for index, row in enumerate(rows):
            if row["family"] in held:
                scores[index] = apply([row], factors)[0]
    return scores, chosen


def paired_family_bootstrap(rows, a, b, reps=4000, seed=0):
    families = sorted({r["family"] for r in rows})
    index = {f: [i for i, r in enumerate(rows) if r["family"] == f] for f in families}
    rng = random.Random(seed)
    observed = macro_mra(rows, a) - macro_mra(rows, b)
    draws = []
    for _ in range(reps):
        pick = [i for f in (rng.choice(families) for _ in families) for i in index[f]]
        sub = [rows[i] for i in pick]
        da, db = macro_mra(sub, [a[i] for i in pick]), macro_mra(sub, [b[i] for i in pick])
        if da is not None and db is not None:
            draws.append(da - db)
    draws.sort()
    return {"delta": round(observed, 4), "ci95": [round(draws[int(0.025 * len(draws))], 4),
                                                   round(draws[int(0.975 * len(draws)) - 1], 4)]}


def calibrate(journal_path, labels_path, k=5):
    rows = _rows(load_journal(journal_path), load_labels(labels_path))
    identity = apply(rows, fit(rows, "identity"))
    report = {"n": len(rows), "families": len({r["family"] for r in rows}),
              "identity_mra": round(macro_mra(rows, identity), 4), "variants": {}}
    for variant in ("global", "per_category"):
        scores, chosen = cross_validated(rows, variant, k=k)
        report["variants"][variant] = {
            "cv_mra": round(macro_mra(rows, scores), 4),
            "vs_identity": paired_family_bootstrap(rows, scores, identity),
            "factors_per_fold": [{c: round(math.exp(v), 3) for c, v in f["log_factors"].items()}
                                 for f in chosen],
            "shrink_per_fold": [f["shrink"] for f in chosen],
        }
    full = fit(rows, "global")
    report["global_factor_all_rows"] = round(math.exp(full["S2"]), 3)
    return report


def samples(journal_path, labels_path, greedy_journal=None):
    """Score aggregations of the sampled answers, optionally against a greedy run on the same rows."""
    rows = _rows(load_journal(journal_path), load_labels(labels_path))

    def agg(values, how):
        valid = [v for v in (values or []) if v not in (None, 0)]
        if not valid:
            return None
        if how == "first":
            first = (values or [None])[0]
            return first
        if how == "median":
            ordered = sorted(valid)
            m = len(ordered) // 2
            return ordered[m] if len(ordered) % 2 else 0.5 * (ordered[m - 1] + ordered[m])
        if how == "mean":
            return sum(valid) / len(valid)
        if how == "log_median":
            logs = sorted(math.log(abs(v)) for v in valid)
            m = len(logs) // 2
            return math.exp(logs[m] if len(logs) % 2 else 0.5 * (logs[m - 1] + logs[m]))
        raise ValueError(how)

    variants = {how: [mra(agg(r["samples"], how), r["truth"]) for r in rows]
                for how in ("first", "median", "mean", "log_median")}
    report = {"n": len(rows), "mra": {how: round(macro_mra(rows, s), 4) for how, s in variants.items()},
              "median_vs_first": paired_family_bootstrap(rows, variants["median"], variants["first"])}
    spreads = []
    for r in rows:
        valid = [abs(v) for v in (r["samples"] or []) if v not in (None, 0)]
        if len(valid) >= 2:
            spreads.append(math.log10(max(valid) / min(valid)))
    report["median_sample_spread_log10"] = round(sorted(spreads)[len(spreads) // 2], 3) if spreads else None
    if greedy_journal and Path(greedy_journal).exists():
        greedy_rows = _rows(load_journal(greedy_journal), load_labels(labels_path))
        greedy = [mra(r["pred"], r["truth"]) for r in greedy_rows]
        report["mra"]["greedy"] = round(macro_mra(rows, greedy), 4)
        report["median_vs_greedy"] = paired_family_bootstrap(rows, variants["median"], greedy)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("calibrate", "samples"):
        p = sub.add_parser(name)
        p.add_argument("--journal", required=True)
        p.add_argument("--labels", required=True)
        p.add_argument("--out", required=True)
        if name == "samples":
            p.add_argument("--greedy-journal")
    args = parser.parse_args(argv)
    if args.command == "calibrate":
        report = calibrate(args.journal, args.labels)
        print(f"\033[1;36m▶ calibration on {report['n']} rows, {report['families']} families\033[0m")
        print(f"  identity MRA {report['identity_mra']}")
        for name, v in report["variants"].items():
            d = v["vs_identity"]
            colour = "\033[32m" if d["ci95"][0] > 0 else "\033[2m"
            print(f"  {colour}{name:13s} CV MRA {v['cv_mra']}  Δ {d['delta']:+.4f} {d['ci95']}\033[0m")
    else:
        report = samples(args.journal, args.labels, args.greedy_journal)
        print(f"\033[1;36m▶ sampled answers, {report['n']} rows\033[0m  {report['mra']}")
        print(f"  median vs first sample {report['median_vs_first']}")
        if "median_vs_greedy" in report:
            print(f"  median vs greedy       {report['median_vs_greedy']}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  \033[32m✔\033[0m {args.out}")


if __name__ == "__main__":
    main()
