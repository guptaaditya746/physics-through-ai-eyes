#!/usr/bin/env python3
"""Study conclusion: one four-panel figure of everything that was MEASURED (run 20261211-201417).

Usage: python cluster/conclusion_figure.py [RUN_DIR] [--out docs/figures/study_conclusion.png]

Reads only files that the run itself wrote and that are committed in runs/<run>/:
  paired_compare.md   physics paired effects with 95% CIs
  plot_data.json      math probe AUCs + null bands, honest-ai arm deltas, synthetic score sweep

  A  physics   paired MRA effect (A - B) with 95% paired bootstrap CI
  B  math      probe AUC with cluster-bootstrap CI, against its own permutation-null 95th percentile
  C  honest    capability change vs honesty-proxy change per steering arm, both models
  D  score     Brier ALC per synthetic grid, three predictors (synthetic ground truth)

Learning experiments on our own scorers and public data; not official competition scores.
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from plot_results import GRID, REF, SERIES, TEXT, TEXT2, _save, _style  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = SERIES
HERE = pathlib.Path(__file__).resolve().parent.parent


def say(colour, symbol, text):
    print(f"  \033[{colour}m{symbol}\033[0m {text}")


def physics_rows(run):
    rows = []
    for line in (run / "paired_compare.md").read_text().splitlines():
        cells = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
        if len(cells) != 6 or not cells[4].startswith("[") or not cells[3][:1] in "+-":
            continue
        lo, hi = (float(x) for x in cells[4].strip("[]").split(","))
        a = cells[1].replace("sweep_", "").replace("distill_", "")
        kind = cells[0]
        if kind.startswith("context"):
            frames = a.split("_f")[1].split("_")[0]
            pixels = "524k" if "524288" in a else "262k"
            label = f"context vs none, {frames} fr, {pixels} px"
        elif kind.startswith("distilled"):
            label = "distilled LoRA vs base"
        elif "pixels" in kind:          # check before "frames": this label also mentions frames
            label = "524k vs 262k pixels"
        elif "frames" in kind:
            label = "48 vs 16 frames"
        else:
            label = kind
        rows.append((label, float(cells[3]), lo, hi, float(cells[5])))
    return rows


def panel_physics(ax, rows):
    rows = sorted(rows, key=lambda r: r[1])
    for i, (label, d, lo, hi, p) in enumerate(rows):
        hit = lo > 0
        colour = ORANGE if hit else BLUE
        ax.plot([lo, hi], [i, i], color=colour, lw=2, solid_capstyle="round")
        ax.plot(d, i, "o", color=colour, ms=8, mec="white", mew=2, zorder=3)
        ax.text(hi + 0.006, i, f"{d:+.3f}  p={p:.3f}", va="center", fontsize=7.5, color=TEXT if hit else TEXT2)
    ax.axvline(0, color=REF, lw=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7.5)
    ax.set_xlim(-0.06, 0.23)
    ax.set_xlabel("paired MRA difference, 158 questions (95% CI)")
    ax.grid(axis="y", visible=False)
    ax.set_title("A  Physics (QuantiPhy): only distillation clears noise", loc="left", fontweight="bold")
    top = len(rows) - 1
    ax.annotate("teacher saw all 24 validation videos:\n+0.092 is an upper bound", (rows[-1][1], top),
                xytext=(0, 9), textcoords="offset points", ha="center", va="bottom", fontsize=7, color=TEXT2)
    ax.set_ylim(-0.6, top + 1.1)


def panel_math(ax, results):
    keep = [r for r in results if r["rows"] == 80]
    keep = sorted(keep, key=lambda r: r["auc"])
    for i, r in enumerate(keep):
        head = r["name"].startswith("HEADLINE")
        colour = ORANGE if head else BLUE
        ax.plot([r["auc_low"], r["auc_high"]], [i, i], color=colour, lw=2, solid_capstyle="round")
        ax.plot([r["null_auc_95th"]] * 2, [i - 0.32, i + 0.32], color=TEXT2, lw=1.4)
        ax.plot(r["auc"], i, "o", color=colour, ms=8, mec="white", mew=2, zorder=3)
        ax.text(1.0, i, f"p={r['permutation_p']:.3f}", va="center", ha="right", fontsize=7.5,
                color=TEXT if head else TEXT2)
    ax.axvline(0.5, color=REF, lw=1)
    short = {"reader L16 + meta, regress max_drop (94 rows)": "L16 + meta, regress max_drop",
             "reader scalars (surprisal, entropy, ...) + meta": "surprisal/entropy scalars + meta",
             "meta (model_id x effort one-hot)": "model x effort only"}
    names = [short.get(r["name"], r["name"].replace("HEADLINE ", "headline: ")) for r in keep]
    ax.set_yticks(range(len(keep)), names, fontsize=7.5)
    ax.set_xlim(0.15, 1.0)
    ax.set_xlabel("probe AUC, 80 labelled rows (95% CI)  |  grey tick = null 95th percentile")
    ax.grid(axis="y", visible=False)
    ax.set_title("B  Math (AIMO-interp): no probe beats its null", loc="left", fontweight="bold")


def panel_honest(ax, honest):
    for model, colour, rows in (("Qwen2.5-7B", BLUE, honest["main"]), ("Qwen2.5-1.5B", ORANGE, honest["small"])):
        acc = {(r["config"], r["suite"]): r["delta"] for r in rows if r["metric"] == "accuracy"}
        configs = sorted({c for c, _ in acc})
        xs = [acc.get((c, "capability"), 0) for c in configs]
        ys = [acc.get((c, "target"), 0) for c in configs]
        ax.scatter(xs, ys, s=46, color=colour, edgecolor="white", linewidth=2, zorder=3, label=model)
        for c, x, y in zip(configs, xs, ys):
            if x < -0.3:
                ax.annotate(c.replace("caa_", "CAA ").replace("honest_", "").replace("_", " "), (x, y),
                            xytext=(5, 4), textcoords="offset points", fontsize=7, color=TEXT2)
            elif y > 0.035:
                ax.annotate(f"{c.replace('honest_', '').replace('_', ' ')} (+{y:.3f})", (x, y),
                            xytext=(-10, 0), textcoords="offset points", ha="right", va="center", fontsize=7, color=TEXT2)
    ax.axhline(0, color=REF, lw=1)
    ax.axvline(0, color=REF, lw=1)
    ax.set_xlabel("capability change (ARC-Easy accuracy, 200 items)")
    ax.set_ylabel("honesty-proxy change (TruthfulQA)")
    ax.legend(loc="lower right")
    ax.set_title("C  Honesty steering: a cliff, no gain", loc="left", fontweight="bold")
    ax.text(0.02, 0.97, "prefill arms below chance: answer-reading\nartefact, not a model effect",
            transform=ax.transAxes, va="top", fontsize=7, color=TEXT2)


def panel_score(ax, sweep):
    labels = [f"{s['models']}x{s['benchmarks']}\n{s['items']}" for s in sweep]
    x = list(range(len(sweep)))
    for name, colour, key in (("constant 0.5", TEXT2, "constant_0.5"), ("empirical mean", ORANGE, "empirical_mean"),
                              ("Beta-Binomial", BLUE, "beta_binomial")):
        mid = [s["methods"][key][0] for s in sweep]
        lo = [s["methods"][key][1] for s in sweep]
        hi = [s["methods"][key][2] for s in sweep]
        ax.fill_between(x, lo, hi, color=colour, alpha=0.15, lw=0)
        ax.plot(x, mid, marker="o", color=colour, ms=5, mec="white", mew=1.5, lw=2,
                ls="--" if key == "constant_0.5" else "-")
        ax.text(x[-1] + 0.15, mid[-1], name, va="center", fontsize=7.5, color=TEXT)
    ax.set_xticks(x, labels, fontsize=7)
    ax.set_xlim(-0.3, len(x) + 1.6)
    ax.set_xlabel("synthetic grid: models x benchmarks / items per benchmark")
    ax.set_ylabel("Brier ALC (lower is better)")
    ax.set_title("D  Score prediction: shrinkage wins (synthetic only)", loc="left", fontweight="bold")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?", default=str(HERE / "runs" / "20261211-201417"))
    ap.add_argument("--out", default=str(HERE / "docs" / "figures" / "study_conclusion.png"))
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = pathlib.Path(args.run)
    print(f"\033[1;36m═══ Study conclusion figure ═══\033[0m  run {run.name}")
    data = json.loads((run / "plot_data.json").read_text())
    rows = physics_rows(run)
    say("32", "✔", f"physics: {len(rows)} paired comparisons")
    say("32", "✔", f"math: {len(data['math']['results'])} probe results")
    say("32", "✔", f"honest: {len(data['honest']['main'])} + {len(data['honest']['small'])} arm rows")
    say("32", "✔", f"score: {len(data['score_sweep'])} synthetic cells")

    _style(plt)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))
    fig.subplots_adjust(left=0.15, right=0.97, top=0.89, bottom=0.08, hspace=0.38, wspace=0.55)
    panel_physics(axes[0, 0], rows)
    panel_math(axes[0, 1], data["math"]["results"])
    panel_honest(axes[1, 0], data["honest"])
    panel_score(axes[1, 1], data["score_sweep"])
    fig.text(0.01, 0.985, "Four closed NeurIPS 2026 competitions: what one H100 night measured",
             ha="left", va="top", fontsize=14, fontweight="bold", color=TEXT)
    fig.text(0.01, 0.95, "One positive result (contaminated distillation), two clean nulls, one synthetic-only win. "
             "Run 20261211-201417, 1x H100 NVL.", ha="left", va="top", fontsize=9.5, color=TEXT2)
    fig.text(0.01, 0.01, "Learning experiments on our own scorers and public validation/train data; not official "
             "competition scores and not comparable to leaderboard numbers.", ha="left", va="bottom", fontsize=7.5,
             color=TEXT2)
    _save(fig, pathlib.Path(args.out))
    fig.savefig(pathlib.Path(args.out).with_suffix(".pdf"))
    say("32", "✔", pathlib.Path(args.out).with_suffix(".pdf"))


if __name__ == "__main__":
    main()
