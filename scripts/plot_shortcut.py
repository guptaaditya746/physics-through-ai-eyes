"""Chart and animation for the "does it measure or copy?" check.

  python scripts/plot_shortcut.py                       # chart, from results/shortcut_20261228.json
  python scripts/plot_shortcut.py --video scene.mp4     # also the animation (one of our own simulated scenes)
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "figures"
BLUE, ORANGE, TEXT, SOFT, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
STYLE = {"font.family": "DejaVu Sans", "text.color": TEXT, "axes.labelcolor": SOFT, "xtick.color": SOFT,
         "ytick.color": TEXT, "axes.edgecolor": GRID}
# One simulated test scene, picked because it shows the shortcut clearly. It is an example, not evidence.
EXAMPLE = {"question": "How fast is the white box?", "given": "Given: the green box moves at 7.57 cm/s",
           "answers": [("Truth", 17.1, SOFT), ("Base model", 7.57, ORANGE), ("Distilled model", 15.14, BLUE)]}


def clean(ax, grid="x"):
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def chart(data, path):
    base, distilled = data["models"]["base"], data["models"]["distilled"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2))
    rows = [("Same kind of quantity\n(speed given, speed asked)", "copied_same_kind", "given_number_is_the_answer_same_kind"),
            ("All questions", "copied", "given_number_is_the_answer")]
    for y, (_, key, right_key) in enumerate(rows[::-1]):
        for shift, value, colour, name in ((0.27, base[key], ORANGE, "Base model"), (0, distilled[key], BLUE, "Distilled model"),
                                           (-0.27, data[right_key], "#bdbdbd", "Copying would be right")):
            left.barh(y + shift, 100 * value, height=0.24, color=colour, label=name if y == 1 else None)
            left.text(100 * value + 0.7, y + shift, f"{100 * value:.0f}%", va="center", fontsize=10)
    left.set_yticks([0, 1], [r[0] for r in rows[::-1]])
    left.set(xlim=(0, 52), ylim=(-0.5, 1.95), xlabel="Answers that repeat the given number, %")
    left.legend(frameon=False, ncols=3, loc="upper left", fontsize=8.5, handlelength=1, columnspacing=1.2)
    left.set_title("The model often repeats the number it was given", loc="left", fontsize=12, weight="bold")
    kinds = ["length", "speed", "acceleration"]
    for y, k in enumerate(kinds[::-1]):
        a, b = base["rank_correlation"][k], distilled["rank_correlation"][k]
        right.plot([a, b], [y, y], color=GRID, lw=5, zorder=1)
        right.scatter(a, y, s=80, color=ORANGE, zorder=2)
        right.scatter(b, y, s=80, color=BLUE, zorder=3)
        right.text(a - 0.015, y, f"{a:.2f}", ha="right", va="center", fontsize=10)
        right.text(b + 0.015, y, f"{b:.2f}", va="center", fontsize=10)
    right.set_yticks(range(3), [k.capitalize() for k in kinds[::-1]])
    right.set(xlim=(0.45, 1.02), ylim=(-0.5, 2.6), xlabel="Rank correlation of answer and truth (1 = perfect order)")
    right.set_title("After training, answers follow motion better", loc="left", fontsize=12, weight="bold")
    for ax in (left, right):
        clean(ax)
    fig.text(0.01, 0.01, "600 questions on our own simulated scenes, 16 frames. Exploratory: no rule was fixed before this check.",
             fontsize=8.5, color=SOFT)
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=3)
    fig.savefig(path, dpi=160)


def animation(video, path):
    import io

    import imageio.v3 as iio
    from PIL import Image

    images, frames = [], list(iio.imiter(video))
    for i in range(len(frames) + 15):
        grow = min(1.0, i / (0.7 * len(frames)))
        fig, (scene, bars) = plt.subplots(1, 2, figsize=(9.2, 3.7), gridspec_kw={"width_ratios": [1.15, 1]})
        scene.imshow(frames[min(i, len(frames) - 1)])
        scene.axis("off")
        scene.set_title(EXAMPLE["given"], loc="left", fontsize=10.5, color=SOFT)
        for y, (name, value, colour) in enumerate(EXAMPLE["answers"][::-1]):
            bars.barh(y, value * grow, height=0.55, color=colour)
            if grow == 1:
                bars.text(value + 0.4, y, f"{value:g}", va="center", fontsize=11)
        bars.axvline(7.57, color=TEXT, lw=1, ls="--")
        bars.text(7.75, 2.44, "the given number", fontsize=8.5)
        bars.set_yticks(range(3), [a[0] for a in EXAMPLE["answers"][::-1]], fontsize=10.5)
        bars.set(xlim=(0, 20.5), ylim=(-0.5, 2.75), xlabel="cm/s")
        bars.set_title(EXAMPLE["question"], loc="left", fontsize=12, weight="bold")
        clean(bars)
        fig.tight_layout()
        buffer = io.BytesIO()
        fig.savefig(buffer, dpi=88, facecolor="white")
        plt.close(fig)
        images.append(Image.open(buffer).convert("RGB"))
    palette = images[-1].quantize(96)
    images = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    images[0].save(path, save_all=True, append_images=images[1:], duration=[100] * (len(images) - 1) + [2000], loop=0, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video")
    args = parser.parse_args()
    plt.rcParams.update(STYLE)
    chart(json.loads((ROOT / "results" / "shortcut_20261228.json").read_text()), FIGURES / "shortcut.png")
    if args.video:
        animation(args.video, FIGURES / "one_scene.gif")
