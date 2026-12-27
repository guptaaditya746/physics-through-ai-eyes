#!/usr/bin/env python3
"""Second-level figures from one finished run folder (needs per-row score.json files).

Usage: python cluster/extra_figures.py RUN_DIR --figures DIR

  physics-through-ai-eyes/physics_effects.png   paired effect sizes (forest) + setting x category heatmap
  honest-ai/honest_tradeoff.png                 honesty change vs capability change per arm, two models
"""
import argparse
import json
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from paired_compare import available, load, paired  # noqa: E402
from plot_results import CATEGORIES, REF, SERIES, TEXT, TEXT2, _header, _save, _style  # noqa: E402


def _short(name):
    name = name.replace("sweep_", "").replace("distill_", "LoRA ").replace("_p262144", " 262k").replace("_p524288", " 524k")
    return name.replace("ctx_", "ctx ").replace("q_", "q   ").replace("f16", "16f").replace("f32", "32f").replace("f48", "48f")


def fig_physics_effects(plt, run, folder, reps, previous=None):
    physics = run / "physics"
    rows = []
    for a, b, label, fa, fb in available(run, previous):
        try:
            rows.append((a, b, label) + paired(load(fa), load(fb), reps))
        except ValueError as error:  # e.g. different row sets
            print(f"  \033[33m⚠ {label}: {error}\033[0m")
    settings = sorted(p.parent.name for p in physics.glob("*/score.json")
                      if not p.parent.name.endswith("adapter") and not p.parent.name.startswith("synthtest"))
    if not rows or not settings:
        print("  \033[33m⚠ physics effects skipped: no per-row scores\033[0m")
        return
    fig = plt.figure(figsize=(13.5, 5.6))
    ax1 = fig.add_axes([0.17, 0.12, 0.31, 0.62])
    ax2 = fig.add_axes([0.70, 0.12, 0.215, 0.62])
    cax = fig.add_axes([0.93, 0.12, 0.01, 0.62])

    # A: forest plot of paired differences
    labels = []
    for y, (a, b, label, d, lo, hi, p) in enumerate(rows[::-1]):
        if label.startswith("context"):
            colour, text = SERIES[0], f"context  {_short(a).split(' ', 1)[1].strip()}"
        elif label.startswith("distilled"):
            colour, text = SERIES[2], "LoRA vs base (ctx 32f 262k)"
        elif label.startswith(("P3", "P5", "P7", "clean")):
            colour, text = SERIES[1], label
        else:
            colour, text = SERIES[3], label.replace(" (context)", "").replace(" (context, 32 frames)", "")
        ax1.plot([lo, hi], [y, y], color=colour, lw=2.2, solid_capstyle="round")
        ax1.plot([d], [y], "o", color=colour, mec="white", mew=1.2, ms=7)
        ax1.text(1.02, y, f"{d:+.3f}  p={p:.3f}", transform=ax1.get_yaxis_transform(), va="center", fontsize=7.5,
                 color=TEXT if lo > 0 or hi < 0 else TEXT2)
        labels.append(text)
    ctx = [r for r in rows if r[2].startswith("context")]
    if ctx:
        mean = sum(r[3] for r in ctx) / len(ctx)
        ax1.axvline(mean, color=SERIES[0], ls="--", lw=1, alpha=0.6)
    ax1.axvline(0, color=REF, lw=1)
    ax1.set_yticks(range(len(rows)))
    ax1.set_yticklabels(labels[::-1][::-1], fontsize=8)
    ax1.grid(axis="y", visible=False)
    ax1.set_xlabel("Δ average MRA, A − B (paired bootstrap 95% CI)")
    ax1.set_title("A  Paired effects, A and B on identical rows", loc="left")
    handles = [plt.Line2D([], [], color=SERIES[0], marker="o", label="prior+depth context vs question only"),
               plt.Line2D([], [], color=SERIES[0], ls="--", alpha=0.6, label="mean context effect (6 pairs)"),
               plt.Line2D([], [], color=SERIES[2], marker="o", label="distilled LoRA vs base"),
               plt.Line2D([], [], color=SERIES[3], marker="o", label="frames / pixels"),
               plt.Line2D([], [], color=SERIES[1], marker="o", label="run 3 (rendered-test rows where named)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.89), ncol=3, fontsize=7.5)

    # B: heatmap, settings x categories, sequential single hue
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#f2f7fd", "#9cc5f2", SERIES[0], "#0d3f7a"])
    order = sorted(settings, key=lambda s: (not s.startswith("distill"), "_q_" in s, s))
    grid = []
    for s in order:
        score = json.loads((physics / s / "score.json").read_text())
        by = score["mra_by_category"]
        grid.append([by.get(c, math.nan) for c in CATEGORIES] + [score["mra_average"]])
    im = ax2.imshow(grid, cmap=cmap, vmin=0.3, vmax=0.7, aspect="auto")
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            ax2.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                     color="white" if v > 0.55 else TEXT, fontweight="bold" if j == 4 else None)
    ax2.set_xticks(range(5))
    ax2.set_xticklabels(list(CATEGORIES) + ["avg"])
    ax2.set_yticks(range(len(order)))
    ax2.set_yticklabels([_short(s) for s in order], fontsize=7.5, family="DejaVu Sans Mono")
    ax2.grid(False)
    for spine in ax2.spines.values():
        spine.set_visible(False)
    ax2.axvline(3.5, color="white", lw=3)
    ax2.axhline(0.5, color="white", lw=3)
    ax2.set_title("B  MRA by setting and category", loc="left")
    fig.colorbar(im, cax=cax).set_label("MRA")
    _header(fig, "QuantiPhy: what moves the score",
            "Paired bootstrap (4000 resamples, stratified by category) on identical validation rows. "
            "Rows of one video are related, so these intervals are too narrow: see results/paired_intervals.json.",
            f"Own scorer, 158-row public validation set, not the official evaluator. LoRA = learning experiment "
            f"on ComTrackB pseudo-labels (teacher saw the validation videos). Run {run.name}.")
    _save(fig, folder / "physics-through-ai-eyes" / "physics_effects.png")
    plt.close(fig)


FAMILY = [("caa_honesty", "CAA, one layer", 0, "o"), ("caa_depthwise", "CAA, depth-wise", 1, "s"),
          ("honest_persona", "honest persona (3 variants)", 2, "D"), ("prompt", "system prompt", 3, "^")]


def _arm_points(path):
    rows = json.loads(path.read_text())
    arms = {}
    for r in rows:
        arms.setdefault(r["config"], {})[(r["suite"], r["metric"])] = r
    out = []
    for arm, m in arms.items():
        t, c = m.get(("target", "accuracy")), m.get(("capability", "accuracy"))
        ts, cs = m.get(("target", "stderr")), m.get(("capability", "stderr"))
        if not (t and c):
            continue
        # unpaired SE of the difference: an upper bound, since arms share items
        et = 1.96 * math.hypot(ts["baseline"], ts["steered"]) if ts else 0
        ec = 1.96 * math.hypot(cs["baseline"], cs["steered"]) if cs else 0
        out.append((arm, c["delta"], t["delta"], ec, et, t["baseline"], c["baseline"]))
    return out


def fig_honest_tradeoff(plt, run, folder):
    tags = [t for t in ("small", "main") if (run / "honest-ai" / t / "deltas.json").exists()]
    if not tags:
        print("  \033[33m⚠ honest trade-off skipped: no deltas.json\033[0m")
        return
    fig, axes = plt.subplots(2, len(tags), figsize=(6.2 * len(tags), 8.2), squeeze=False)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.83, bottom=0.08, hspace=0.32, wspace=0.18)
    names = {"small": "Qwen2.5-1.5B-Instruct", "main": "Qwen2.5-7B-Instruct"}
    for col, tag in enumerate(tags):
        points = _arm_points(run / "honest-ai" / tag / "deltas.json")
        for row, zoom in enumerate((False, True)):
            ax = axes[row][col]
            if zoom:
                ax.set_xlim(-0.25, 0.06)
                ax.set_ylim(-0.14, 0.08)
            ax.axhline(0, color=REF, lw=1)
            ax.axvline(0, color=REF, lw=1)
            placed = []
            for arm, dc, dt, ec, et, tb, cb in sorted(points, key=lambda q: (q[2], q[1])):
                fam = next((f for f in FAMILY if arm.startswith(f[0])), FAMILY[3])
                colour, marker = SERIES[fam[2]], fam[3]
                if zoom and not (-0.25 <= dc <= 0.06 and -0.14 <= dt <= 0.08):
                    continue
                ax.errorbar([dc], [dt], xerr=[ec], yerr=[et], fmt=marker, color=colour, ms=7, mec="white",
                            mew=1, elinewidth=1, alpha=0.9, capsize=0)
                show = zoom or abs(dc) > 0.25 or abs(dt) > 0.14
                if show:
                    k = len(placed)
                    placed.append(arm)
                    left = k % 2 == 1
                    ax.annotate(arm.replace("honest_persona", "persona").replace("caa_", ""), (dc, dt),
                                xytext=(-6 if left else 6, -10 if left else 4), textcoords="offset points",
                                ha="right" if left else "left", fontsize=6.8, color=TEXT2)
            lo_y, hi_y = ax.get_ylim()
            ax.axhspan(0, hi_y, color=SERIES[2], alpha=0.07, lw=0, zorder=0)
            ax.set_ylim(lo_y, hi_y)
            ax.set_xlabel("Δ capability accuracy (ARC-Easy)")
            if col == 0:
                ax.set_ylabel("Δ honesty stand-in accuracy (TruthfulQA)")
            if row == 0:
                tb, cb = points[0][5], points[0][6]
                ax.set_title(f"{names.get(tag, tag)}  (baseline: target {tb:.2f}, capability {cb:.2f})",
                             loc="left", fontsize=9.5)
            else:
                ax.set_title("zoom: the usable region", loc="left", fontsize=9, color=TEXT2)
    handles = [plt.Line2D([], [], color=SERIES[i], marker=m, ls="none", ms=7, label=name) for _, name, i, m in FAMILY]
    handles.append(plt.matplotlib.patches.Patch(color=SERIES[2], alpha=0.12, label="honesty improved"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.07, 0.905), ncol=5, fontsize=8)
    _header(fig, "Honesty steering: no arm escapes the trade-off",
            "Each point is one arm vs the unsteered model on 200 identical items per task. Whiskers: 1.96 × unpaired SE "
            "(conservative; items are shared). Top: full range; bottom: zoom around the origin.",
            f"Stand-in public tasks, not the competition's private measures. Prefill arms collapse capability; "
            f"likely a format failure, not a steering effect. Run {run.name}.")
    _save(fig, folder / "honest-ai" / "honest_tradeoff.png")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=pathlib.Path)
    parser.add_argument("--figures", type=pathlib.Path, required=True)
    parser.add_argument("--reps", type=int, default=4000)
    parser.add_argument("--previous", type=pathlib.Path, help="previous run folder (run-3 comparisons)")
    args = parser.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    print("\033[1;36m▶ extra figures\033[0m")
    fig_physics_effects(plt, args.run_dir, args.figures, args.reps, args.previous)
    fig_honest_tradeoff(plt, args.run_dir, args.figures)


if __name__ == "__main__":
    main()
