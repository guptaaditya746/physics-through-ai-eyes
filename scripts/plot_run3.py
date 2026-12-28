"""Chart of the tests of 28 December 2026, from results/run3_20261228.json only.

  python scripts/plot_run3.py        # writes docs/figures/run3.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, TEXT, SOFT, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
TYPES = [("S2", "size given, 2D"), ("D2", "motion given, 2D"), ("S3", "size given, 3D"), ("D3", "motion given, 3D")]


def draw(data, path):
    audit, order, scale = data["leak_audit"], data["frame_order"], data["scale_correction"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT, "axes.labelcolor": SOFT,
                         "xtick.color": SOFT, "ytick.color": TEXT, "axes.edgecolor": GRID})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.15]})

    for y, (key, _) in enumerate(TYPES[::-1]):
        old, new = audit["by_category"][key]["old"], audit["by_category"][key]["new"]
        left.plot([old, new], [y, y], color=GRID, lw=5, zorder=1, solid_capstyle="round")
        left.scatter(old, y, s=80, color=ORANGE, zorder=2, label="Base model" if y == 3 else None)
        left.scatter(new, y, s=80, color=BLUE, zorder=2, label="Distilled model" if y == 3 else None)
        left.text(new + 0.008, y, f"+{new - old:.3f}", va="center", fontsize=10)
    left.set_yticks(range(4), [f"{k} ({name})" for k, name in TYPES[::-1]])
    left.set(xlim=(0.34, 0.54), ylim=(-0.6, 4.1), xlabel="Score (MRA, 0 to 1)")
    left.legend(frameon=False, loc="upper left", ncols=2, fontsize=9, handletextpad=0.2)
    left.set_title("The distilled model also wins on 600 new scenes", loc="left", fontsize=12, weight="bold")

    f32 = scale["f32"]["variants"]
    rows = [("Distilled, benchmark videos\n(teacher had seen them)", 0.092, [0.040, 0.148], ORANGE),
            ("Distilled, new scenes\n(nobody had seen them)", audit["distilled_minus_base"]["difference"],
             audit["distilled_minus_base"]["interval"], BLUE),
            ("Frames shuffled\ninstead of in order", order["shuffled_minus_ordered"]["difference"],
             order["shuffled_minus_ordered"]["interval"], SOFT),
            ("Answers rescaled,\none factor", f32["global"]["vs_identity"]["delta"], f32["global"]["vs_identity"]["ci95"], SOFT),
            ("Answers rescaled,\nfactor per type", f32["per_category"]["vs_identity"]["delta"],
             f32["per_category"]["vs_identity"]["ci95"], SOFT)]
    right.axvline(0, color=TEXT, lw=1)
    right.axvline(audit["limit"], color=BLUE, lw=1, ls="--")
    right.text(audit["limit"] + 0.002, 4.52, "limit set before the test", fontsize=8.5, color=BLUE)
    for y, (_, value, (low, high), colour) in enumerate(rows[::-1]):
        right.plot([low, high], [y, y], color=colour, lw=2.5)
        right.scatter(value, y, s=60, color=colour, zorder=3)
        right.text(0.155, y, f"{value:+.3f}", va="center", fontsize=10)
    right.set_yticks(range(5), [r[0] for r in rows[::-1]], fontsize=9.5)
    right.set(xlim=(-0.05, 0.182), ylim=(-0.6, 4.9), xlabel="Change in score, with 95% interval")
    right.set_title("What changed the score, and what did not", loc="left", fontsize=12, weight="bold")
    for ax in (left, right):
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    fig.text(0.01, 0.01, "Our own scorer, 4B model. Left and blue: 600 simulated scenes, 16 frames. Others: 158 questions on 24 benchmark videos.",
             fontsize=8.5, color=SOFT)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    draw(json.loads((ROOT / "results" / "run3_20261228.json").read_text()), ROOT / "docs" / "figures" / "run3.png")
