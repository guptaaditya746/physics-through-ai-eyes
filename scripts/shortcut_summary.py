"""Does the model measure, or does it repeat the number it was given? Exploratory check of 28 December 2026, CPU.

Every question gives one known scale, such as "diameter of the red ball = 9.4 cm". An answer counts as copied
when it equals that number (as written, or converted to the asked unit).

  python scripts/shortcut_summary.py --labels questions_test.csv --model base=FILE.jsonl --model distilled=FILE.jsonl

Input: saved answers on our own simulated test scenes (one per video, so scenes are independent). Writes averages only.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from physics_through_ai_eyes.answer_contract import requested_unit  # noqa: E402

METRES = {"mm": 0.001, "cm": 0.01, "m": 1.0, "km": 1000.0}


def kind(text):
    return "acceleration" if "acceleration" in text else "speed" if re.search("speed|velocity", text) else "length"


def given_number(row):
    """The given number as written, and converted to the asked unit."""
    value, unit = re.search(r"=\s*([\d.]+)\s*(\w+)", row["ground_truth_prior"]).groups()
    asked = re.match(r"mm|cm|km|m", requested_unit(row["question"]))[0]
    return float(value), float(value) * METRES[unit] / METRES[asked]


def is_copy(answer, given):
    return any(abs(answer - g) <= 0.01 * abs(g) for g in given)


def ranks(x):
    order = np.argsort(np.argsort(x))
    return order.astype(float)


def interval(values, rng, reps=5000):
    values = np.asarray(values, float)
    draws = values[rng.integers(0, len(values), (reps, len(values)))].mean(1)
    return [round(float(q), 4) for q in np.quantile(draws, [0.025, 0.975])]


def summarise(rows, models, seed=0):
    rng = np.random.default_rng(seed)
    given = [given_number(r) for r in rows]
    truth = np.array([float(r["ground_truth_posterior"]) for r in rows])
    kinds = np.array([kind(r["question"]) for r in rows])
    same = np.array([kind(r["ground_truth_prior"]) == k for r, k in zip(rows, kinds)])
    out = {"questions": len(rows), "same_kind_questions": int(same.sum()),
           "given_number_is_the_answer": round(float(np.mean([is_copy(t, g) for t, g in zip(truth, given)])), 4),
           "given_number_is_the_answer_same_kind": round(float(np.mean([is_copy(t, g) for t, g, s in zip(truth, given, same) if s])), 4),
           "models": {}}
    copied = {}
    for name, answers in models.items():
        x = np.array([answers.get(r[""], np.nan) for r in rows], float)
        copied[name] = c = np.array([not np.isnan(a) and is_copy(a, g) for a, g in zip(x, given)], float)
        ok = ~np.isnan(x)
        out["models"][name] = {
            "no_answer": int((~ok).sum()), "copied": round(c.mean(), 4), "copied_interval": interval(c, rng),
            "copied_same_kind": round(c[same].mean(), 4), "copied_other_kind": round(c[~same].mean(), 4),
            "rank_correlation": {k: round(float(np.corrcoef(ranks(x[ok & (kinds == k)]), ranks(truth[ok & (kinds == k)]))[0, 1]), 3)
                                 for k in ("length", "speed", "acceleration")}}
    names = list(models)
    for name in names[1:]:
        change = copied[name] - copied[names[0]]
        out["models"][name]["copied_minus_" + names[0]] = {"difference": round(change.mean(), 4), "interval": interval(change, rng)}
    return out


def load(path):
    answers = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        try:
            answers[row["item_id"]] = float(row["parsed_value"])
        except (TypeError, ValueError):
            pass
    return answers


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", required=True)
    parser.add_argument("--model", action="append", required=True, metavar="NAME=JOURNAL")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "shortcut_20261228.json")
    args = parser.parse_args(argv)
    rows = list(csv.DictReader(open(args.labels, encoding="utf-8")))
    result = summarise(rows, {n: load(p) for n, p in (m.split("=", 1) for m in args.model)})
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
