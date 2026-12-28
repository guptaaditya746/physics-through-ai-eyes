"""Chart for the changed-number test, from results/number_test_20261228.json.

  python scripts/plot_number_test.py
"""
import json

import matplotlib.pyplot as plt
from plot_shortcut import BLUE, FIGURES, ORANGE, ROOT, SOFT, STYLE, TEXT, clean

GROUPS = [("grows_without_copying", "Grows about 1.7 times (right reaction)", "#2a9d6f"),
          ("copies", "Copies the given number", ORANGE),
          ("stays_the_same", "Stays the same: ignores the new scale", "#8c8c8c"),
          ("something_else", "Something else", "#d4d4d4"), ("no_answer", "No answer", "#efefef")]


def chart(data, path):
    names = [("distilled", "Distilled model"), ("base", "Base model")]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw={"width_ratios": [1, 1.7]})
    for y, (key, _) in enumerate(names):
        copy = data["models"][key]["copy"]
        mean, (low, high) = 100 * copy["mean"], [100 * v for v in copy["interval"]]
        left.plot([low, high], [y, y], color=BLUE if key == "distilled" else ORANGE, lw=3, solid_capstyle="round")
        left.scatter(mean, y, s=90, color=BLUE if key == "distilled" else ORANGE, zorder=3)
        left.text(mean, y + 0.16, f"{mean:.0f}%", ha="center", fontsize=11)
        start = 0
        for group, _, colour in GROUPS:
            share = 100 * data["models"][key]["answers"][group] / data["used_scenes"]
            right.barh(y, share, left=start, height=0.5, color=colour, edgecolor="white", lw=1.5)
            if share > 5:
                dark = group in ("something_else", "copies")
                right.text(start + share / 2, y, f"{share:.0f}%", ha="center", va="center", fontsize=11,
                           color=TEXT if dark else "white", weight="bold")
            start += share
    near = 100 * data["models"]["base"]["near"]
    left.axvline(near, color=SOFT, lw=1, ls="--")
    left.text(near + 0.4, 1.52, "wrong numbers close by: under 1%", fontsize=8.5, color=SOFT)
    left.set(xlim=(0, 21), xticks=[0, 5, 10, 15, 20], ylim=(-0.5, 1.7), xlabel="Answers that repeat the changed number, %")
    left.set_yticks([0, 1], [n for _, n in names])
    left.set_title("Both models copy, the distilled one less", loc="left", fontsize=12, weight="bold")
    right.set(xlim=(0, 100), ylim=(-0.5, 1.7), xlabel="Scenes, %")
    right.set_yticks([0, 1], ["", ""])
    right.set_title("Every length grew 1.7 times. What did the answer do?", loc="left", fontsize=12, weight="bold")
    clean(left)
    clean(right)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in GROUPS]
    fig.legend(handles, [t for _, t, _ in GROUPS], loc="lower center", ncols=5, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.09), handlelength=1, columnspacing=1.3)
    fig.text(0.01, 0.015, f"{data['used_scenes']} new simulated scenes, each asked twice. Bars on the left: 95% intervals. The left rule was fixed "
             "before the answers; the right side\nis a description. One base answer that copies counts as \"no answer\" on the right, because the first version of that scene had none.", fontsize=8.5, color=SOFT)
    fig.tight_layout(rect=(0, 0.15, 1, 1), w_pad=2)
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    plt.rcParams.update(STYLE)
    chart(json.loads((ROOT / "results" / "number_test_20261228.json").read_text()), FIGURES / "number_test.png")
