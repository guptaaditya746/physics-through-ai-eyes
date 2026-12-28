"""Chart for "ask five times, take the median", from results/run3_20261228.json.

  python scripts/plot_samples.py        # writes docs/figures/samples.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, TEXT, SOFT, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def draw(d, path):
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT, "axes.labelcolor": SOFT,
                         "xtick.color": TEXT, "ytick.color": TEXT, "axes.edgecolor": GRID})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
    normal, medians = d["one_normal_answer"], d["median_of"]
    left.axhline(normal, color=ORANGE, lw=2)
    left.text(5.2, normal + 0.0012, f"one normal answer  {normal:.3f}", ha="right", va="bottom", color=ORANGE, fontsize=10)
    x = [int(n) for n in medians]
    left.plot(x, list(medians.values()), color=BLUE, lw=2.5, marker="o", ms=9)
    for n, value in zip(x, medians.values()):
        left.text(n, value + 0.0028, f"{value:.3f}", ha="center", fontsize=10)
    left.set_xticks(x, ["1", "median\nof 3", "median\nof 5"])
    left.set(xlim=(0.6, 5.4), ylim=(0.435, 0.492), xlabel="Random answers used", ylabel="Score (MRA)")
    left.set_title("More answers, slowly better", loc="left", fontsize=12, weight="bold")
    left.grid(axis="y", color=GRID, lw=0.8)
    rows = [("Median of 5\nvs one normal answer", "five_minus_normal", BLUE), ("One random answer\nvs one normal answer", "one_sampled_minus_normal", SOFT),
            ("Median of 5\nvs one random answer", "five_minus_one_sampled", SOFT), ("Median of 5\nvs median of 3", "five_minus_three", SOFT)]
    right.axvline(0, color=TEXT, lw=1)
    for y, (_, key, colour) in enumerate(rows[::-1]):
        low, high = d[key]["interval"]
        right.plot([low, high], [y, y], color=colour, lw=2.5)
        right.scatter(d[key]["difference"], y, s=60, color=colour, zorder=3)
        right.text(0.08, y, f"{d[key]['difference']:+.3f}", va="center", fontsize=10)
    right.set_yticks(range(4), [r[0] for r in rows[::-1]], fontsize=9.5)
    right.set(xlim=(-0.03, 0.095), ylim=(-0.6, 3.6), xlabel="Change in score, with 95% interval")
    right.set_title("Only the full step is clear of zero", loc="left", fontsize=12, weight="bold")
    right.grid(axis="x", color=GRID, lw=0.8)
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    fig.text(0.01, 0.01, "Base 4B model, 158 questions on 24 benchmark videos, 16 frames, our own scorer, one set of random answers.",
             fontsize=8.5, color=SOFT)
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=3)
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    draw(json.loads((ROOT / "results" / "run3_20261228.json").read_text())["median_of_five"], ROOT / "docs" / "figures" / "samples.png")
