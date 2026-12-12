#!/usr/bin/env python3
"""Paired bootstrap between physics settings of one run (same 158 validation rows).

Usage: python cluster/paired_compare.py RUN_DIR [--previous PREV_RUN_DIR] [--reps 4000] [--out paired.md]

A setting missing from RUN_DIR/physics is looked up in PREV_RUN_DIR/physics (run 3 compares its
new settings with run-2 journals; found missing by the 2026-12-12 CPU dry run, which showed that
no run-3 comparison was ever made). The P5 (leak audit) and P7 (clean adapter) decisions of
cluster/NEXT_RUN_PLAN.md are printed from these intervals.

Both settings are scored on the same rows, so the difference is resampled row by row
(stratified by category, equal-weight category average, like the MRA average).
This is much tighter than comparing two separate 95% bands.
"""
import argparse
import json
import pathlib
import random

PAIRS = [(f"sweep_ctx_f{f}_p{p}", f"sweep_q_f{f}_p{p}", "context vs question only")
         for f in (16, 32, 48) for p in (262144, 524288)]
PAIRS += [
    ("distill_ctx_f32_p262144", "sweep_ctx_f32_p262144", "distilled LoRA vs base, same settings"),
    ("sweep_ctx_f48_p262144", "sweep_ctx_f16_p262144", "48 vs 16 frames (context)"),
    ("sweep_ctx_f32_p524288", "sweep_ctx_f32_p262144", "524k vs 262k pixels (context, 32 frames)"),
]

RUN3_PAIRS = [
    ("clean_ctx_f32_p262144", "sweep_ctx_f32_p262144", "P7 clean LoRA vs base, validation"),
    ("clean_ctx_f32_p262144", "distill_ctx_f32_p262144", "clean vs distilled LoRA, validation"),
    ("samples5_ctx_f16_p262144", "sweep_ctx_f16_p262144", "P3 median of 5 samples vs greedy"),
    ("synthtest_distill", "synthtest_base", "P5 distilled vs base, rendered test"),
    ("synthtest_clean", "synthtest_base", "clean vs base, rendered test"),
]
VALIDATION_GAIN_DISTILL = 0.092  # run-2 paired gain of the distilled adapter (plan, P5)


def find(run, previous, name):
    """score.json of a setting: this run first, then the previous run."""
    for root in (run, previous):
        if root is not None and (root / "physics" / name / "score.json").exists():
            return root / "physics" / name / "score.json"
    return None


def available(run, previous=None):
    """(a, b, label, score_a, score_b) for every comparison whose two settings exist.
    Run-2 sweep comparisons stay within one run; run-3 comparisons may use the previous run."""
    out = []
    for pairs, prev in ((PAIRS, None), (RUN3_PAIRS, previous)):
        for a, b, label in pairs:
            fa, fb = find(run, prev, a), find(run, prev, b)
            if fa and fb:
                out.append((a, b, label, fa, fb))
    return out


def load(path):
    rows = json.loads(path.read_text())["rows"]
    return {r["row_index"]: (r["category"], r["mra"]) for r in rows}


def category_average(rows, idx):
    cats = {}
    for i in idx:
        c, m = rows[i]
        cats.setdefault(c, []).append(m)
    return sum(sum(v) / len(v) for v in cats.values()) / len(cats)


def paired(a, b, reps, seed=0):
    if sorted(a) != sorted(b):
        raise ValueError("the two settings were scored on different rows")
    idx = sorted(a)
    by_cat = {}
    for i in idx:
        by_cat.setdefault(a[i][0], []).append(i)
    observed = category_average(a, idx) - category_average(b, idx)
    rng = random.Random(seed)
    draws = []
    for _ in range(reps):
        sample = [rng.choice(v) for v in by_cat.values() for _ in v]
        draws.append(category_average(a, sample) - category_average(b, sample))
    draws.sort()
    low, high = draws[int(0.025 * reps)], draws[int(0.975 * reps) - 1]
    p = min(1.0, 2 * min(sum(d <= 0 for d in draws), sum(d >= 0 for d in draws)) / reps)
    return observed, low, high, p


def decisions(results):
    """Pre-registered P5 and P7 read-outs (NEXT_RUN_PLAN.md, success criteria)."""
    lines = []
    for label, d, lo, hi in results:
        if label.startswith("P7"):
            lines.append(f"- P7 clean adapter: {'COUNTS' if lo > 0 else 'does not count'} "
                         f"(paired 95% [{lo:+.3f}, {hi:+.3f}] vs base; rule: lower bound above 0)")
        if label.startswith("P5"):
            third = VALIDATION_GAIN_DISTILL / 3
            lines.append(f"- P5 leak audit: rendered-test gain {d:+.3f} is "
                         f"{'UNDER' if d < third else 'not under'} a third of the validation gain "
                         f"({third:.3f}) -> {'treat the validation gain as mostly leakage' if d < third else 'no leakage verdict'}")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=pathlib.Path)
    parser.add_argument("--previous", type=pathlib.Path, help="previous run folder (run-2 journals)")
    parser.add_argument("--reps", type=int, default=4000)
    parser.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args(argv)
    lines = ["| comparison | A | B | A - B | paired 95% | p (two-sided) |", "| --- | --- | --- | --- | --- | --- |"]
    print(f"\033[1;36m▶ paired bootstrap, {args.reps} resamples, rows stratified by category\033[0m")
    found = available(args.run_dir, args.previous)
    done = {(a, b) for a, b, *_ in found}
    for a, b, label in PAIRS + RUN3_PAIRS:
        if (a, b) not in done:
            print(f"  \033[2mskipped {a} vs {b}: score.json missing\033[0m")
    results = []
    for a, b, label, fa, fb in found:
        try:
            d, lo, hi, p = paired(load(fa), load(fb), args.reps)
        except ValueError as error:
            print(f"  \033[33m⚠ {label}: {error}\033[0m")
            continue
        results.append((label, d, lo, hi))
        colour = "\033[32m" if lo > 0 else ("\033[31m" if hi < 0 else "\033[2m")
        print(f"  {colour}{label:44s} {d:+.3f}  [{lo:+.3f}, {hi:+.3f}]  p~{p:.3f}\033[0m")
        lines.append(f"| {label} | `{a}` | `{b}` | {d:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {p:.3f} |")
    extra = decisions(results)
    for line in extra:
        print("  " + line)
    if args.out:
        args.out.write_text("\n".join(lines + ([""] + extra if extra else [])) + "\n")
        print(f"  \033[32m✔\033[0m wrote {args.out}")


if __name__ == "__main__":
    main()
