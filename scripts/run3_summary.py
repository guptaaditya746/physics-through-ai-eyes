"""Four planned tests, run on 28 December 2026: frame order, scale correction, leak audit, median of five answers. CPU, about a minute.

  python scripts/run3_summary.py --run FOLDER --labels validation_dataset.csv --synth-labels questions_test.csv

FOLDER holds the raw answers (not in this repo):
  december/{f16,f32,distilled}.jsonl   saved answers of run 20261211-201417, 32 or 16 frames, context, 262k pixels
  ordered.jsonl, shuffled.jsonl        28 December, 16 frames, normal and shuffled order
  samples5.jsonl                       28 December, five sampled answers per question, 16 frames
  synth_base.jsonl, synth_distilled.jsonl   base and distilled model on 600 rendered questions
Writes averages and intervals to results/run3_20261228.json: no questions, answers or video names.
The rules were fixed in cluster/NEXT_RUN_PLAN.md before any of these results existed.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from physics_through_ai_eyes import r6  # noqa: E402
from physics_through_ai_eyes.intervals import bootstrap_interval, few_groups_interval, mean_difference  # noqa: E402
from physics_through_ai_eyes.run3_analysis import CATEGORIES, calibrate, load_journal, load_labels, mra  # noqa: E402

VALIDATION_GAIN = 0.092  # distilled minus base on the validation videos
KINDS = ("length", "speed", "acceleration")


class Answers:
    """Scores of several runs on the same questions."""

    def __init__(self, labels):
        truth = load_labels(labels)
        questions = r6._questions(labels)
        self.keys, self.truth = sorted(truth), truth
        self.category = [truth[k]["category"] for k in self.keys]
        self.video = [truth[k]["family"] for k in self.keys]
        self.kind = np.array([r6.derivative_order(questions[k]) for k in self.keys])

    def scores(self, path):
        journal = load_journal(path)
        missing = [k for k in self.keys if k not in journal]
        if missing:
            raise SystemExit(f"{path}: {len(missing)} of {len(self.keys)} questions have no answer")
        return np.array([mra(journal[k].get("parsed_value"), self.truth[k]["truth"]) for k in self.keys])

    def average(self, scores):
        return round(mean_difference(scores, self.category), 4)

    def compare(self, new, old):
        d = new - old
        low, high, p = bootstrap_interval(d, self.category, self.video)
        strict = few_groups_interval(d, self.category, self.video)
        return {"difference": round(mean_difference(d, self.category), 4), "interval": [round(low, 4), round(high, 4)],
                "strict": [round(float(x), 4) for x in strict], "p": round(p, 4)}

    def by_group(self, new, old, names, groups):
        return {n: {"questions": int((groups == g).sum()), "old": round(float(old[groups == g].mean()), 4),
                    "new": round(float(new[groups == g].mean()), 4)} for g, n in names if (groups == g).any()}


def shuffle_rule(a, reference, shuffled, reps=20000):
    """Inside each video family: loss on speed and acceleration questions minus loss on length questions."""
    drop, family = reference - shuffled, np.array(a.video)
    values, category = [], []
    for f in sorted(set(a.video)):
        moving, still = (family == f) & (a.kind > 0), (family == f) & (a.kind == 0)
        if moving.any() and still.any():
            values.append(drop[moving].mean() - drop[still].mean())
            category.append(a.category[int(np.flatnonzero(family == f)[0])])
    values, category = np.array(values), np.array(category)
    rng, draws, middle = np.random.default_rng(0), np.zeros(reps), []
    present = sorted(set(category))
    for c in present:
        v = values[category == c]
        middle.append(v.mean())
        draws += v[rng.integers(0, len(v), (reps, len(v)))].mean(1) / len(present)
    low, high = np.quantile(draws, [0.025, 0.975])
    return {"families": len(values), "difference": round(float(np.mean(middle)), 4),
            "interval": [round(float(low), 4), round(float(high), 4)], "rule_met": bool(low > 0)}


def median_of_five(a, run):
    """Median of several sampled answers against one normal answer (no random sampling)."""
    journal = load_journal(run / "samples5.jsonl")
    greedy = a.scores(run / "december" / "f16.jsonl")
    again = a.scores(run / "ordered.jsonl")

    def median_score(key, n):
        values = [v for v in journal[key]["sample_values"][:n] if v is not None]
        return mra(float(np.median(values)) if values else None, a.truth[key]["truth"])

    scores = {n: np.array([median_score(k, n) for k in a.keys]) for n in (1, 3, 5)}
    return {"questions": len(a.keys), "one_normal_answer": a.average(greedy),
            "median_of": {str(n): a.average(s) for n, s in scores.items()},
            "five_minus_normal": a.compare(scores[5], greedy), "five_minus_normal_repeat": a.compare(scores[5], again),
            "one_sampled_minus_normal": a.compare(scores[1], greedy), "five_minus_one_sampled": a.compare(scores[5], scores[1]),
            "five_minus_three": a.compare(scores[5], scores[3]),
            "by_kind": a.by_group(scores[5], greedy, list(enumerate(KINDS)), a.kind),
            "by_category": a.by_group(scores[5], greedy, [(c, c) for c in CATEGORIES], np.array(a.category))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--run", "--labels", "--synth-labels"):
        parser.add_argument(name, required=True, type=pathlib.Path)
    args = parser.parse_args(argv)
    out = ROOT / "results" / "run3_20261228.json"
    a = Answers(args.labels)
    december, ordered, shuffled = (a.scores(args.run / f"{n}.jsonl") for n in ("december/f16", "ordered", "shuffled"))
    result = {"frame_order": {
        "questions": len(a.keys), "videos": len(set(a.video)), "ordered": a.average(ordered), "shuffled": a.average(shuffled),
        "shuffled_minus_ordered": a.compare(shuffled, ordered), "repeat_minus_december": a.compare(ordered, december),
        "by_kind": a.by_group(shuffled, ordered, list(enumerate(KINDS)), a.kind),
        "rule": "loss on speed/acceleration minus loss on length, December answers as reference; interval above 0",
        "rule_result": shuffle_rule(a, december, shuffled)}}
    result["scale_correction"] = {"rule": "corrected minus uncorrected on videos not used for fitting; interval above 0",
                                  **{n: calibrate(args.run / "december" / f"{n}.jsonl", args.labels)
                                     for n in ("f32", "f16", "distilled")}}
    if (args.run / "samples5.jsonl").exists():
        result["median_of_five"] = median_of_five(a, args.run)
    if (args.run / "synth_distilled.jsonl").exists():
        s = Answers(args.synth_labels)
        base, distilled = (s.scores(args.run / f"{n}.jsonl") for n in ("synth_base", "synth_distilled"))
        change = s.compare(distilled, base)
        result["leak_audit"] = {
            "questions": len(s.keys), "videos": len(set(s.video)), "base": s.average(base), "distilled": s.average(distilled),
            "distilled_minus_base": change, "validation_gain": VALIDATION_GAIN,
            "by_category": s.by_group(distilled, base, [(c, c) for c in CATEGORIES], np.array(s.category)),
            "by_kind": s.by_group(distilled, base, list(enumerate(KINDS)), s.kind),
            "rule": "gain under a third of the validation gain: treat the validation gain as mostly leakage",
            "limit": round(VALIDATION_GAIN / 3, 4), "mostly_leakage": change["difference"] < VALIDATION_GAIN / 3}
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
