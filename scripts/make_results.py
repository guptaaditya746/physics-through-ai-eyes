"""Rebuild results/ and the charts from the saved run. CPU, about 10 seconds.

  python scripts/make_results.py --validation-csv validation_dataset.csv

The scores in runs/ do not say which video a question belongs to. That link is in the public file
`validation_dataset.csv` (40 KB) of https://huggingface.co/datasets/PaulineLi/QuantiPhy-validation.
It is read here and never saved: results/ holds only averages and intervals.
"""
import argparse
import csv
import hashlib
import json
import pathlib
import re
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "cluster")]

from paired_compare import available, paired  # noqa: E402

from physics_through_ai_eyes.intervals import bootstrap_interval, few_groups_interval, mean_difference  # noqa: E402
from physics_through_ai_eyes.mra import CATEGORIES, THRESHOLDS, row_mra  # noqa: E402

RUN = ROOT / "runs" / "20261211-201417"
RESULTS, FIGURES = ROOT / "results", ROOT / "docs" / "figures"


def rounded(values):
    return [round(v, 5) for v in values]


def score_rows_of(path):
    rows = json.loads(path.read_text())["rows"]
    return [r["category"] for r in rows], [r["mra"] for r in rows]


def videos_in_row_order(path, categories):
    """The video of each scored question. The category of every row must agree, or we stop."""
    with open(path, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = [(r["inference_type"][:1] + r["video_type"][1:2]).upper() for r in rows]
    if expected != categories:
        raise SystemExit("the CSV rows do not line up with the scored rows; the public file may have changed")
    return [r["video_id"].strip() for r in rows]


def settings_table():
    """Average scores and typical error of every tested setting."""
    table = {}
    for path in sorted(RUN.glob("physics*/*/score.json")):
        score = json.loads(path.read_text())
        bias = json.loads((path.parent / "inspection.json").read_text())["bias"]
        table[path.parent.name] = {
            "earlier_run": path.parent.parent.name == "physics_prev",
            "questions": score["n"], "invalid": score["invalid_count"], "mra": round(score["mra_average"], 5),
            "mra_by_category": {c: round(score["mra_by_category"][c], 5) for c in CATEGORIES},
            "typical_error_percent": {c: round(100 * (10 ** bias[c]["median_log10_ratio"] - 1), 1) for c in CATEGORIES}}
    return table


def paired_table(videos):
    """Every comparison, with the old interval (questions) and the new ones (videos)."""
    rows, context = [], []
    for a, b, label, path_a, path_b in available(RUN):
        categories, first = score_rows_of(path_a)
        _, second = score_rows_of(path_b)
        difference = [x - y for x, y in zip(first, second)]
        if label.startswith("context"):
            context.append(difference)
        rows.append(compare(label, a, b, difference, categories, videos,
                            paired(*({i: (c, m) for i, (c, m) in enumerate(zip(categories, s))}
                                     for s in (first, second)), 4000)))
    average = [sum(values) / len(values) for values in zip(*context)]
    categories, _ = score_rows_of(path_a)
    rows.append(compare("context vs question only, average of the 6 settings", None, None, average, categories, videos,
                        (None, *bootstrap_interval(average, categories))))
    return rows


def compare(label, a, b, difference, categories, videos, by_question):
    low, high, p = bootstrap_interval(difference, categories, videos)
    return {"comparison": label, "a": a, "b": b, "difference": round(mean_difference(difference, categories), 5),
            "by_question": {"interval": rounded(by_question[1:3]), "p": round(by_question[3], 4)},
            "by_video": {"interval": rounded((low, high)), "p": round(p, 4)},
            "by_video_strict": {"interval": rounded(few_groups_interval(difference, categories, videos))}}


def distillation_facts():
    """Counts behind the training story, read from the logs of the run."""
    clean = re.sub(r"\x1b\[[0-9;]*m", "", (RUN / "distill_data.log").read_text())
    names = ("questions", "dropped_validation_family", "kept", "kept_videos", "kept_validation_videos",
             "kept_validation_families")
    facts = {name: int(re.search(rf"^\s+{name}\s+(\d+)\s*$", clean, re.M).group(1)) for name in names}
    log = (RUN / "distill_train.log").read_text()
    done = json.loads(log[log.index('{\n  "adapter_dir"'): log.rindex("}") + 1])
    return {"training_set": facts, "training_rows": done["training_rows"], "optimizer_steps": done["optimizer_steps"],
            "hours": round(done["seconds"] / 3600, 2), "loss_first_5_steps": round(done["loss"]["first_mean"], 3),
            "loss_last_5_steps": round(done["loss"]["last_mean"], 3),
            "trainable_numbers": int(re.search(r"trainable=([\d,]+)", log).group(1).replace(",", ""))}


def save(name, data):
    (RESULTS / name).write_text(json.dumps(data, indent=1) + "\n")
    print("wrote", RESULTS / name)


# ---------------------------------------------------------------- charts
def label_of(row):
    if row["a"] is None:
        return "context, average of the 6"
    if row["comparison"].startswith("context"):
        frames, pixels = re.search(r"_f(\d+)_p(\d+)", row["a"]).groups()
        return f"context, {frames} frames, {int(pixels) // 1000}k pixels"
    return {"distilled": "distilled model vs base", "48 vs 16 ": "48 vs 16 frames",
            "524k vs 2": "524k vs 262k pixels"}[row["comparison"][:9]]


def draw_effects(plt, rows, settings):
    from matplotlib.colors import LinearSegmentedColormap
    figure = plt.figure(figsize=(13, 5.6))
    left, right = figure.add_axes([0.17, 0.12, 0.35, 0.74]), figure.add_axes([0.715, 0.12, 0.265, 0.74])
    order = sorted(rows, key=lambda r: (not r["comparison"].startswith("distilled"), "vs question" in r["comparison"],
                                        r["a"] is not None))[::-1]
    for y, row in enumerate(order):
        distilled = row["comparison"].startswith("distilled")
        colour = "#f97230" if distilled else "#1f77e0"
        left.plot(row["by_question"]["interval"], [y + 0.17] * 2, color="#b0b0b0", lw=2)
        left.plot(row["by_video_strict"]["interval"], [y - 0.17] * 2, color=colour, lw=1.2, alpha=0.6)
        left.plot(row["by_video"]["interval"], [y - 0.17] * 2, color=colour, lw=3.4, solid_capstyle="butt")
        left.plot([row["difference"]] * 2, [y + 0.17, y - 0.17], "o", color=colour, ms=5, mec="white", mew=0.8)
        left.text(1.02, y, f"{row['difference']:+.3f}", va="center", fontsize=9, transform=left.get_yaxis_transform())
    left.axvline(0, color="#333333", lw=1)
    left.set_yticks(range(len(order)), [label_of(r) for r in order], fontsize=9)
    left.set_xticks([-0.05, 0, 0.05, 0.1, 0.15])
    left.set_xlabel("change of the score (MRA), 95% interval")
    left.set_title("What changes the score?", loc="left", fontsize=11)
    left.grid(axis="x", color="#e8e8e8", lw=0.8)
    left.set_axisbelow(True)
    left.spines[["top", "right"]].set_visible(False)
    keys = [plt.Line2D([], [], color="#b0b0b0", lw=2, label="old: resample questions"),
            plt.Line2D([], [], color="#1f77e0", lw=3.4, label="new: resample videos"),
            plt.Line2D([], [], color="#1f77e0", lw=1.2, alpha=0.6, label="strict: few videos")]
    left.legend(handles=keys, fontsize=8, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.72))
    names = [n for n in settings if not settings[n]["earlier_run"]]
    names.sort(key=lambda n: (not n.startswith("distill"), "_q_" in n, n))
    grid = [[settings[n]["mra_by_category"][c] for c in CATEGORIES] + [settings[n]["mra"]] for n in names]
    colours = LinearSegmentedColormap.from_list("blue", ["#f2f7fd", "#9cc5f2", "#257de0", "#0d3f7a"])
    right.imshow(grid, cmap=colours, vmin=0.3, vmax=0.7, aspect="auto")
    for y, line in enumerate(grid):
        for x, value in enumerate(line):
            right.text(x, y, f"{value:.2f}", ha="center", va="center", fontsize=8, fontweight="bold" if x == 4 else None,
                       color="white" if value > 0.5 else "#191919")
    right.set_xticks(range(5), [*CATEGORIES, "average"])
    text = []
    for name in names:
        kind, frames, pixels = re.search(r"(ctx|q)_f(\d+)_p(\d+)", name).groups()
        prefix = "distilled" if name.startswith("distill") else "context" if kind == "ctx" else "question only"
        text.append(f"{prefix}, {frames} fr, {int(pixels) // 1000}k px")
    right.set_yticks(range(len(names)), text, fontsize=8)
    right.axvline(3.5, color="white", lw=3)
    right.axhline(0.5, color="white", lw=3)
    right.tick_params(length=0)
    right.spines[:].set_visible(False)
    right.set_title("Score by setting and question type", loc="left", fontsize=11)
    figure.text(0.01, 0.965, "Only the distilled model clearly changes the score, and its teacher had trained on the validation videos",
                fontsize=13, fontweight="bold", va="center")
    figure.text(0.01, 0.012, "158 public validation questions on 24 videos, our own scorer, not the official one. "
                "Run 20261211-201417.", fontsize=8, color="#666666")
    figure.savefig(FIGURES / "physics_effects.png", dpi=150, metadata={"Software": None})
    plt.close(figure)


def draw_sweep(plt, videos):
    """The frame and resolution sweep, with bands that resample videos."""
    import plot_results
    entries = []
    for path in sorted(RUN.glob("physics/*/score.json")):
        categories, scores = score_rows_of(path)
        kind, context, frames, pixels = re.match(r"(sweep|distill)_(ctx|q)_f(\d+)_p(\d+)$", path.parent.name).groups()
        intervals = {}
        for panel in ("Average", *CATEGORIES):
            keep = [i for i, c in enumerate(categories) if panel in ("Average", c)]
            data = [[values[i] for i in keep] for values in (scores, categories, videos)]
            intervals[panel] = [mean_difference(*data[:2]), *bootstrap_interval(*data)[:2]]
        entries.append({"name": path.parent.name, "kind": kind, "context": context == "ctx", "frames": int(frames),
                        "pixels": int(pixels), "intervals": intervals})
    plot_results._style(plt)
    with tempfile.TemporaryDirectory() as folder:
        folder = pathlib.Path(folder)
        plot_results.fig_physics_sweep(plt, {"run": RUN.name, "physics": entries, "band": "whole videos"}, folder)
        (FIGURES / "quantiphy_sweep.png").write_bytes(
            (folder / "physics-through-ai-eyes" / "quantiphy_sweep.png").read_bytes())
    plt.rcdefaults()


def draw_metric(plt):
    figure, axis = plt.subplots(figsize=(7.5, 3.8))
    errors = [e / 10 for e in range(-1000, 1001)]
    axis.step(errors, [row_mra(1 + e / 100, 1.0) or 0.0 for e in errors], where="mid", color="#1f77e0", lw=2)
    for error in (-46, -14, 3):
        value = row_mra(1 + error / 100, 1.0)
        axis.plot(error, value, "o", color="#f97230", ms=8)
        axis.annotate(f"{error:+d}% off: {value:.1f}", (error, value), xytext=(-8 if error < 0 else 10, 2),
                      textcoords="offset points", ha="right" if error < 0 else "left", va="bottom", fontsize=9)
    axis.set(xlabel="error of the answer (%)", ylabel="score of one answer (MRA)", ylim=(0, 1.1))
    axis.set_title(f"MRA counts how many of {len(THRESHOLDS)} limits the error stays under", fontsize=11)
    axis.grid(color="#e8e8e8", lw=0.8)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(FIGURES / "mra_steps.png", dpi=130, metadata={"Software": None})
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--validation-csv", required=True, type=pathlib.Path)
    args = parser.parse_args(argv)
    categories, _ = score_rows_of(RUN / "physics" / "sweep_ctx_f16_p262144" / "score.json")
    videos = videos_in_row_order(args.validation_csv, categories)
    settings, rows = settings_table(), paired_table(videos)
    per_category = {c: len({v for v, k in zip(videos, categories) if k == c}) for c in CATEGORIES}
    sizes = [videos.count(v) for v in set(videos)]
    save("scores.json", settings)
    save("paired_intervals.json", {
        "questions": len(videos), "videos": len(sizes), "videos_per_category": per_category,
        "questions_per_video": {"fewest": min(sizes), "most": max(sizes)},
        "video_list": "PaulineLi/QuantiPhy-validation, validation_dataset.csv, sha256 "
                      + hashlib.sha256(args.validation_csv.read_bytes()).hexdigest(),
        "comparisons": rows})
    save("distillation.json", distillation_facts())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    draw_effects(plt, rows, settings)
    draw_metric(plt)
    draw_sweep(plt, videos)


if __name__ == "__main__":
    main()
