"""Chart for the clean model, from results/clean_20261228.json.

  python scripts/plot_clean.py
"""
import json

import matplotlib.pyplot as plt
from plot_shortcut import BLUE, FIGURES, ORANGE, ROOT, SOFT, STYLE, clean

GREEN = "#2a9d6f"
TESTS = [("simulated_scenes", "Own simulated scenes\n600 questions"), ("benchmark_videos_32_frames", "Benchmark videos\n158 questions, 24 videos")]
MODELS = [("base", "Base model", ORANGE), ("distilled", "Distilled (teacher's answers)", BLUE), ("clean", "Clean (own simulated scenes)", GREEN)]
GAINS = [("simulated_scenes", "Simulated scenes"), ("benchmark_videos_32_frames", "Benchmark videos, 32 frames\n(this one decides)"),
         ("benchmark_videos_16_frames", "Benchmark videos, 16 frames")]


def chart(data, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
    for x, (test, _) in enumerate(TESTS):
        for i, (model, _, colour) in enumerate(MODELS):
            value = data[test]["score"][model]
            left.bar(x + 0.27 * (i - 1), value, width=0.25, color=colour)
            left.text(x + 0.27 * (i - 1), value + 0.012, f"{value:.2f}", ha="center", fontsize=11)
    left.set(ylim=(0, 0.8), ylabel="Score (0 to 1)")
    left.set_xticks(range(len(TESTS)), [name for _, name in TESTS])
    left.set_title("Best in its own world, not on the benchmark", loc="left", fontsize=12, weight="bold")
    for y, (test, _) in enumerate(GAINS):
        gain = data[test]["clean_minus_base"]
        colour = GREEN if gain["interval"][0] > 0 else "#8c8c8c"
        right.plot(gain["interval"], [y, y], color=colour, lw=3, solid_capstyle="round")
        right.scatter(gain["difference"], y, s=90, color=colour, zorder=3)
        right.text(gain["difference"], y - 0.2, f"{gain['difference']:+.3f}", ha="center", fontsize=11)
    right.axvline(0, color=SOFT, lw=1)
    right.set(xlim=(-0.07, 0.36), ylim=(2.5, -0.5), xlabel="Clean model minus base model")
    right.set_yticks(range(len(GAINS)), [name for _, name in GAINS])
    right.set_title("On the benchmark the gain is not proven", loc="left", fontsize=12, weight="bold")
    clean(left)
    clean(right)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in MODELS]
    fig.legend(handles, [t for _, t, _ in MODELS], loc="lower left", ncols=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.03, 0.06), handlelength=1)
    fig.text(0.01, 0.02, "Bars on the right: 95% intervals, drawing whole videos. Green: clear of zero. Grey: not proven. The rule was fixed before the answers.",
             fontsize=8.5, color=SOFT)
    fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=2)
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    plt.rcParams.update(STYLE)
    chart(json.loads((ROOT / "results" / "clean_20261228.json").read_text()), FIGURES / "clean.png")
