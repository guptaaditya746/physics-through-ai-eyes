"""Does training on simulated scenes alone help on the benchmark videos? The "clean" model of 28 December 2026. CPU, seconds.

  python scripts/clean_summary.py --run FOLDER --labels validation_dataset.csv --synth-labels questions_test.csv --training train_used.json

The model saw only our own simulated scenes with exact answers: no QuantiPhy video, no answer of another model.

RULE, fixed while the model was still training and before it answered any question:
  The December plan said: the clean model counts if its gain on the validation videos has a 95% interval above zero.
  Added now, because there are two settings: 32 frames decides (clean minus base, whole videos are drawn).
  Reported without a rule: 16 frames; the 600 simulated test scenes; clean minus distilled; the kinds of questions.
  The number of training scenes was set by the measured speed and the time left, not by any score.

FOLDER holds the raw answers (not in this repo): december/{f32,distilled}.jsonl, ordered.jsonl, clean_f32.jsonl, clean_f16.jsonl,
synth_base.jsonl, synth_distilled.jsonl, synth_clean.jsonl. Writes averages and intervals to results/clean_20261228.json.
"""
import argparse
import json
import pathlib

import numpy as np
from run3_summary import CATEGORIES, KINDS, ROOT, Answers


def study(a, paths):
    """Scores of all models, and the clean model against each of the others."""
    scores = {name: a.scores(path) for name, path in paths.items()}
    clean, base = scores["clean"], scores["base"]
    result = {"questions": len(a.keys), "videos": len(set(a.video)), "score": {n: a.average(s) for n, s in scores.items()},
              "clean_minus_base": a.compare(clean, base),
              "by_kind": a.by_group(clean, base, list(enumerate(KINDS)), a.kind),
              "by_category": a.by_group(clean, base, [(c, c) for c in CATEGORIES], np.array(a.category))}
    if "distilled" in scores:
        result["clean_minus_distilled"] = a.compare(clean, scores["distilled"])
    return result


def summarise(run, labels, synth_labels):
    real, simulated = Answers(labels), Answers(synth_labels)
    result = {
        "benchmark_videos_32_frames": study(real, {"base": run / "december" / "f32.jsonl", "distilled": run / "december" / "distilled.jsonl",
                                              "clean": run / "clean_f32.jsonl"}),
        "benchmark_videos_16_frames": study(real, {"base": run / "ordered.jsonl", "clean": run / "clean_f16.jsonl"}),
        "simulated_scenes": study(simulated, {"base": run / "synth_base.jsonl", "distilled": run / "synth_distilled.jsonl",
                                              "clean": run / "synth_clean.jsonl"})}
    result["rule"] = "32 frames, clean minus base on the validation videos: 95% interval above 0"
    result["rule_met"] = result["benchmark_videos_32_frames"]["clean_minus_base"]["interval"][0] > 0
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--run", "--labels", "--synth-labels", "--training"):
        parser.add_argument(name, required=True, type=pathlib.Path)
    args = parser.parse_args(argv)
    result = {"training_scenes": len(json.loads(args.training.read_text())), **summarise(args.run, args.labels, args.synth_labels)}
    (ROOT / "results" / "clean_20261228.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
