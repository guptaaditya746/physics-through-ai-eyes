"""Does the model copy the given number? The same scene is asked twice: with the real scale, and with all sizes times 1.7.

If every length in a scene is 1.7 times larger, the video looks the same, and the right answer (length, speed or
acceleration) is 1.7 times larger. A model that measures lands on the given number only by chance.

  python scripts/number_test.py make  --out FOLDER                 # questions for 300 fresh simulated scenes
  python scripts/number_test.py score --run FOLDER                 # writes results/number_test_20261228.json

RULE, fixed before any answer existed:
  Used scenes: the given number (scaled version) is more than 10% away from the right answer.
  copy  = share of answers within 1% of the given number
  near  = the same share for four wrong numbers close to it (0.85, 0.9, 1.1 and 1.15 times the given number), averaged
  1. "The base model copies" is confirmed if copy - near is above zero (95% interval over scenes) and copy is at least 10%.
  2. "The distilled model copies less" is confirmed if its copy share is lower, with a 95% interval below zero.
  3. Reported without a rule: how many answers grow by about 1.7 without copying, stay the same, or do something else.
Added after the answers, also without a rule: the score (MRA) of both versions over all scenes.
"""
import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from physics_through_ai_eyes.run3_analysis import mra  # noqa: E402
from shortcut_summary import given_number, load  # noqa: E402

FACTOR, SCENES = 1.7, 300
NEAR = (0.85, 0.9, 1.1, 1.15)


def scale_text(text, digits):
    """Multiply every measured value (the number after '=' that has a length unit) by FACTOR."""
    return re.sub(r"(=\s*)([\d.]+)(\s*(?:mm|cm|km|m)\b)", lambda m: f"{m[1]}{float(m[2]) * FACTOR:{digits}}{m[3]}", text)


def scaled(row):
    truth = float(row["ground_truth_posterior"]) * FACTOR
    return {**row, "ground_truth_prior": scale_text(row["ground_truth_prior"], ".3g"),
            "depth_info": scale_text(row["depth_info"], ".4f"), "ground_truth_posterior": f"{truth:.4g}"}


def make(out):
    from physics_through_ai_eyes.synth_scenes import CSV_COLUMNS, FPS, make_question, make_scene

    rows = []
    for seed in range(SCENES):  # same seeds and names as the rendered training scenes; base and distilled never saw them
        scene = make_scene(seed)
        kind, question, prior, depth, answer = make_question(scene, random.Random(seed * 7 + 1))
        rows.append({"": f"new-{seed}", "video_id": f"synth_train_{seed}", "video_source": "synthetic", "fps": FPS,
                     "video_type": f"V{'3' if scene['three_d'] else '2'}SY", "inference_type": kind, "question": question,
                     "ground_truth_prior": prior, "depth_info": depth, "ground_truth_posterior": answer})
    out.mkdir(parents=True, exist_ok=True)
    for name, table in (("real", rows), ("scaled", [scaled(r) for r in rows])):
        with (out / f"questions_{name}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(table)


def close(a, b, tolerance):
    return a is not None and abs(a - b) <= tolerance * abs(b)


def mean_interval(values, seed=0, reps=10000):
    v = np.asarray(values, float)
    draws = v[np.random.default_rng(seed).integers(0, len(v), (reps, len(v)))].mean(1)
    return {"mean": round(float(v.mean()), 4), "interval": [round(float(q), 4) for q in np.quantile(draws, [0.025, 0.975])]}


def score(real, big, answers):
    """answers[model][version][item] -> number. Returns averages only."""
    rows = [(a, b, given_number(b)) for a, b in zip(real, big)]
    used = [(a, b, g) for a, b, g in rows if not any(close(float(b["ground_truth_posterior"]), x, 0.1) for x in g)]
    result, copies = {"factor": FACTOR, "scenes": len(rows), "used_scenes": len(used), "models": {}}, {}
    for model, versions in answers.items():
        copy, near, groups = [], [], {"copies": 0, "grows_without_copying": 0, "stays_the_same": 0, "something_else": 0, "no_answer": 0}
        for a, b, g in used:
            new, old = versions["scaled"].get(b[""]), versions["real"].get(a[""])
            copy.append(any(close(new, x, 0.01) for x in g))
            near.append(np.mean([any(close(new, x * f, 0.01) for x in g) for f in NEAR]))
            groups["no_answer" if new is None or old is None else "copies" if copy[-1] else
                   "grows_without_copying" if close(new, old * FACTOR, 0.15) else
                   "stays_the_same" if close(new, old, 0.15) else "something_else"] += 1
        copies[model] = np.array(copy, float)
        excess = mean_interval(copies[model] - np.array(near))
        result["models"][model] = {"copy": mean_interval(copy), "near": round(float(np.mean(near)), 4), "copy_minus_near": excess, "answers": groups}
    base = result["models"]["base"]
    for model, versions in answers.items():
        old, new = (np.array([mra(versions[v].get(r[""]), float(r["ground_truth_posterior"])) for r in table])
                    for v, table in (("real", real), ("scaled", big)))
        result["models"][model]["mra"] = {"real": round(float(old.mean()), 4), "scaled": round(float(new.mean()), 4),
                                          "scaled_minus_real": mean_interval(new - old)}
    less = mean_interval(copies["distilled"] - copies["base"])
    result["distilled_minus_base"] = less
    result["base_copies_confirmed"] = bool(base["copy_minus_near"]["interval"][0] > 0 and base["copy"]["mean"] >= 0.1)
    result["distilled_copies_less_confirmed"] = bool(less["interval"][1] < 0)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("make", "score"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args(argv)
    if args.command == "make":
        return make(args.out)
    real, big = (list(csv.DictReader(open(args.run / f"questions_{n}.csv", encoding="utf-8"))) for n in ("real", "scaled"))
    answers = {m: {v: load(args.run / f"{m}_{v}.jsonl") for v in ("real", "scaled")} for m in ("base", "distilled")}
    result = score(real, big, answers)
    (ROOT / "results" / "number_test_20261228.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
