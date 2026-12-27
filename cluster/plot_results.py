"""Scientific figures for the four repositories, from one overnight results directory.

Two steps, so the figures can be re-drawn anywhere from a small JSON file:

  collect  read an overnight results directory and write a compact plot_data.json
           (bootstrap intervals are computed here, from per-row scores)
  draw     read plot_data.json and write PNG figures, one sub-folder per repository

  python cluster/plot_results.py collect --out RESULTS_DIR            # writes RESULTS_DIR/plot_data.json
  python cluster/plot_results.py draw --data plot_data.json --figures DIR
  python cluster/plot_results.py all --out RESULTS_DIR                 # both; figures in RESULTS_DIR/plots

The driver (run_all.sh) runs `all` at the end and puts plot_data.json inside SUMMARY.md, so
pasting the summary back is enough to re-draw the figures for the READMEs.

Every figure carries its own caveat line (our scorer, stand-in tasks, synthetic data, ...).
Colours: the validated reference categorical palette, fixed order (blue, orange, aqua, yellow);
identity is never colour alone (line style, markers and direct labels).
"""
import argparse
import json
import pathlib
import random
import re
import sys

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # fixed order, never cycled
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
CATEGORIES = ("S2", "D2", "S3", "D3")


# ================================================================ collect
def _load(path):
    try:
        return json.loads(pathlib.Path(path).read_text())
    except Exception:
        return None


def bootstrap_mra(rows, reps=1000, seed=0):
    """Mean and 95% interval of each category's MRA and of the equal-weight average.

    Resamples rows within each category (stratified), as the metric averages categories.
    """
    by_cat = {c: [r["mra"] for r in rows if r.get("category") == c and r.get("mra") is not None] for c in CATEGORIES}
    if not all(by_cat.values()):
        return None
    rng = random.Random(seed)
    point = {c: sum(v) / len(v) for c, v in by_cat.items()}
    point["Average"] = sum(point[c] for c in CATEGORIES) / 4
    draws = {k: [] for k in point}
    for _ in range(reps):
        means = {}
        for c, values in by_cat.items():
            sample = [values[rng.randrange(len(values))] for _ in values]
            means[c] = sum(sample) / len(sample)
            draws[c].append(means[c])
        draws["Average"].append(sum(means.values()) / 4)
    out = {}
    for key, values in draws.items():
        values.sort()
        out[key] = [round(point[key], 4), round(values[int(0.025 * reps)], 4), round(values[int(0.975 * reps) - 1], 4)]
    return out


def _downsample(history, keep=150):
    if len(history) <= keep:
        return history
    stride = len(history) / keep
    return [history[int(i * stride)] for i in range(keep)] + [history[-1]]


def collect(out):
    out = pathlib.Path(out)
    data = {"run": out.name, "physics": [], "previous_physics": []}
    for kind, folder in (("physics", out / "physics"), ("previous_physics", out / "physics_prev")):
        for score_path in sorted(folder.glob("*/score.json")) if folder.exists() else []:
            score = _load(score_path)
            if not score or "rows" not in score:
                continue
            name = score_path.parent.name
            match = re.match(r"(sweep|distill)_(ctx|q)_f(\d+)_p(\d+)$", name)
            entry = {"name": name, "intervals": bootstrap_mra(score["rows"]), "invalid": score.get("invalid_count")}
            if match:
                entry.update(kind=match.group(1), context=match.group(2) == "ctx",
                             frames=int(match.group(3)), pixels=int(match.group(4)))
            data[kind].append(entry)
    history = _load(out / "physics" / "distill_training_history.json")
    if history:
        data["distill_history"] = [{k: h[k] for k in ("step", "loss", "lr")} for h in _downsample(history["history"])]
        data["distill_result"] = {k: history["result"].get(k) for k in ("optimizer_steps", "seconds", "training_rows")}
    probe = _load(out / "math" / "probe" / "report.json")
    if probe:
        data["math"] = {
            "layer_curves": probe.get("layer_curves", {}),
            "results": [{k: r.get(k) for k in ("name", "auc", "auc_low", "auc_high", "null_auc_mean",
                                                "null_auc_95th", "permutation_p", "rows")} for r in probe["results"]],
        }
    honest = {}
    for folder in sorted((out / "honest-ai").glob("*")) if (out / "honest-ai").exists() else []:
        rows = _load(folder / "deltas.json")
        if rows:
            honest[folder.name] = [{k: r[k] for k in ("config", "suite", "metric", "delta")} for r in rows]
    if honest:
        data["honest"] = honest
    sweep = _load(out / "ai-score-predictor" / "sweep.json")
    if sweep:
        data["score_sweep"] = compact_sweep(sweep)
    # run 3 headlines (added after the 2026-12-12 CPU dry run showed they had no figure)
    mask = _load(out / "honest-ai" / "mask_main" / "results.json")
    if mask:
        data["mask"] = {"model": mask.get("model"), "n_test": mask.get("n_test"),
                        "arms": {k: [a["honesty_vs_baseline"][x] for x in ("delta", "lo", "hi")]
                                 + [a.get("arc_vs_baseline", {}).get("delta")]
                                 for k, a in mask["arms"].items() if "honesty_vs_baseline" in a}}
    replay = _load(out / "ai-score-predictor" / "real" / "replay.json")
    if replay:
        sm = replay["summary"]
        data["replay"] = {"benchmarks": sm["benchmarks"],
                          "methods": {m: [r["vs_empirical_mean"], *r["ci"]] for m, r in sm["methods"].items()
                                      if m != "empirical_mean"}}
    probe = _load(out / "math" / "length_probe" / "report.json")
    if probe and probe.get("headline"):
        data["length_probe"] = {"headline": probe["headline"]["auc_nonrobust"], "verdict": probe.get("verdict"),
                                "controls": {k: v["auc_nonrobust"] for k, v in probe.get("controls", {}).items() if v}}
    data["dry_run"] = bool(__import__("os").environ.get("DRY_RUN"))
    return data


def compact_sweep(sweep):
    """Mean and normal-approximation 95% interval over seeds, per method."""
    rows = []
    for r in sweep:
        entry = {"models": r["models"], "benchmarks": r["benchmarks"], "items": r["items"], "seeds": r["seeds"], "methods": {}}
        for method, mean in r["mean_alc_brier"].items():
            values = r.get("per_seed_alc_brier", {}).get(method)
            if values and len(values) > 1:
                sd = (sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5
                half = 1.96 * sd / len(values) ** 0.5
                entry["methods"][method] = [round(mean, 5), round(mean - half, 5), round(mean + half, 5)]
            else:
                entry["methods"][method] = [round(mean, 5), None, None]
        rows.append(entry)
    return rows


# ================================================================ draw helpers
def _style(plt):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 1.6, "lines.markersize": 5, "legend.frameon": False, "legend.fontsize": 8,
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def _header(fig, title, subtitle, footnote):
    fig.text(0.01, 0.985, title, ha="left", va="top", fontsize=12, fontweight="bold", color=TEXT)
    fig.text(0.01, 0.935, subtitle, ha="left", va="top", fontsize=8.5, color=TEXT2)
    fig.text(0.01, 0.01, footnote, ha="left", va="bottom", fontsize=7, color=TEXT2)


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    print(f"  \033[32m✔\033[0m {path}")


# ================================================================ figures
def fig_physics_sweep(plt, data, folder):
    sweep = [e for e in data.get("physics", []) if e.get("kind") == "sweep" and e.get("intervals")]
    if not sweep:
        return
    distill = [e for e in data.get("physics", []) if e.get("kind") == "distill" and e.get("intervals")]
    panels = ("Average",) + CATEGORIES
    fig, axes = plt.subplots(1, 5, figsize=(13.5, 4.4), sharey=True)
    fig.subplots_adjust(left=0.05, right=0.985, top=0.7, bottom=0.18, wspace=0.12)
    series = {}
    for e in sweep:
        series.setdefault((e["context"], e["pixels"]), []).append(e)
    for ax, panel in zip(axes, panels):
        for (context, pixels), entries in sorted(series.items(), key=lambda kv: (not kv[0][0], kv[0][1])):
            entries.sort(key=lambda e: e["frames"])
            x = [e["frames"] for e in entries]
            mid = [e["intervals"][panel][0] for e in entries]
            low = [e["intervals"][panel][1] for e in entries]
            high = [e["intervals"][panel][2] for e in entries]
            colour = SERIES[0] if context else SERIES[1]
            dashed = pixels > 262144
            ax.plot(x, mid, color=colour, ls="--" if dashed else "-", marker="s" if dashed else "o",
                    mfc="white" if dashed else colour, mec=colour, zorder=3)
            if not dashed:
                ax.fill_between(x, low, high, color=colour, alpha=0.13, lw=0, zorder=1)
        for e in distill:
            m, lo, hi = e["intervals"][panel]
            ax.errorbar([e["frames"] + 1.2], [m], yerr=[[m - lo], [hi - m]], fmt="D", color=SERIES[2],
                        mec="white", mew=1.2, ms=7, capsize=3, zorder=4)
        if panel == "Average":
            ax.axhline(0.425, color=REF, ls=":", lw=1.2, zorder=2)
        ax.set_title(panel if panel == "Average" else f"{panel}", loc="left", fontweight="bold" if panel == "Average" else None)
        ax.set_xticks([16, 32, 48])
        ax.set_xlabel("frames per video")
    axes[0].set_ylabel("MRA (higher is better)")
    # direct labels at the right edge, in text ink, next to a colour key
    handles = [
        plt.Line2D([], [], color=SERIES[0], marker="o", label="prior + depth shown, 262k px/frame (band: 95% CI)"),
        plt.Line2D([], [], color=SERIES[0], marker="s", mfc="white", ls="--", label="prior + depth shown, 524k px/frame"),
        plt.Line2D([], [], color=SERIES[1], marker="o", label="question only, 262k px/frame (band: 95% CI)"),
        plt.Line2D([], [], color=SERIES[1], marker="s", mfc="white", ls="--", label="question only, 524k px/frame"),
    ]
    if distill:
        handles.append(plt.Line2D([], [], color=SERIES[2], marker="D", ls="none", ms=7,
                                  label="our distilled LoRA (prior + depth, 32 frames)"))
    handles.append(plt.Line2D([], [], color=REF, ls=":", lw=1.2, label="previous baseline 0.425 (Average panel)"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.045, 0.875), ncol=3, fontsize=7.5,
               columnspacing=1.6, handlelength=2.6)
    _header(fig, "QuantiPhy validation: base model across frames, resolution and prompt context",
            "Mean Relative Accuracy per category and the equal-weight average; shaded bands are 95% bootstrap "
            f"intervals, resampling {data.get('band', 'validation rows')}.",
            f"Our own scorer on the 158-row public validation set, not the official evaluator. Model: "
            f"Code-as-World-VL-4B, greedy, bare numbers accepted. Run {data.get('run', '?')}.")
    _save(fig, folder / "physics-through-ai-eyes" / "quantiphy_sweep.png")
    plt.close(fig)


def _ema(values, alpha=0.1):
    out, current = [], None
    for v in values:
        current = v if current is None else alpha * v + (1 - alpha) * current
        out.append(current)
    return out


def fig_distill_training(plt, data, folder):
    history = data.get("distill_history")
    if not history:
        return
    steps = [h["step"] for h in history]
    loss = [h["loss"] for h in history]
    lr = [h["lr"] for h in history]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    fig.subplots_adjust(left=0.11, right=0.97, top=0.82, bottom=0.14, hspace=0.12)
    ax1.plot(steps, loss, color=SERIES[0], alpha=0.3, lw=0.9)
    ax1.plot(steps, _ema(loss), color=SERIES[0], lw=2)
    ax1.set_yscale("log")
    ax1.set_ylabel("answer-token loss (log)")
    ax2.plot(steps, lr, color=TEXT2, lw=1.4)
    ax2.set_ylabel("learning rate")
    ax2.set_xlabel("optimizer step (8 rows each)")
    ax2.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    result = data.get("distill_result", {})
    _header(fig, "Distillation LoRA: training loss",
            f"{result.get('training_rows', '?')} pseudo-labelled rows (ComTrackB model outputs, not ground truth); "
            f"no validation-video family in training. {(result.get('seconds') or 0) / 3600:.1f} h.",
            f"Thin line: per-step loss; thick: exponential moving average. Run {data.get('run', '?')}.")
    _save(fig, folder / "physics-through-ai-eyes" / "distill_training.png")
    plt.close(fig)


def fig_math(plt, data, folder):
    math_data = data.get("math")
    if not math_data:
        return
    curves = math_data.get("layer_curves") or {}
    results = math_data.get("results") or []
    headline = next((r for r in results if r["name"].startswith("HEADLINE")), None)
    fig = plt.figure(figsize=(13, 4.6))
    ax1 = fig.add_axes([0.055, 0.14, 0.36, 0.64])   # room on the right for model end labels
    ax2 = fig.add_axes([0.71, 0.14, 0.235, 0.64])    # room on the left for feature-set names
    if headline and headline.get("null_auc_mean") is not None:
        ax1.axhspan(headline["null_auc_mean"], headline["null_auc_95th"], color=REF, alpha=0.18, lw=0)
        ax1.legend(handles=[plt.matplotlib.patches.Patch(color=REF, alpha=0.35,
                   label="permutation null, mean to 95th pct (headline set)")],
                   loc="lower left", fontsize=7, frameon=False)
    ax1.axhline(0.5, color=REF, ls=":", lw=1)
    ends = []
    for i, (model, curve) in enumerate(sorted(curves.items())[:4]):
        depth = [(k + 1) / len(curve) for k in range(len(curve))]
        ax1.plot(depth, curve, color=SERIES[i], lw=1.8)
        ends.append([curve[-1], model.split("/")[-1], SERIES[i]])
    ends.sort()
    for k in range(1, len(ends)):  # keep end labels apart
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 0.035)
    for y, label, colour in ends:
        ax1.plot([1.0], [y], marker="o", color=colour, ms=4, clip_on=False)
        ax1.text(1.02, y, label, color=TEXT, fontsize=7.5, va="center")
    ax1.set_xlim(0, 1)
    ax1.set_xlabel("relative depth (layer / number of layers)")
    ax1.set_ylabel("grouped-CV AUC (hidden state alone)")
    ax1.set_title("A  Exploratory: every layer, each model as reader", loc="left", fontsize=9.5)
    # panel B: pre-specified feature sets, interval plot
    shown = [r for r in results if r.get("auc") is not None][:9][::-1]
    for y, r in enumerate(shown):
        colour = SERIES[0] if r["name"].startswith("HEADLINE") else TEXT2
        ax2.plot([r["auc_low"], r["auc_high"]], [y, y], color=colour, lw=2, solid_capstyle="round")
        ax2.plot([r["auc"]], [y], "o", color=colour, mec="white", mew=1, ms=6)
        if r.get("null_auc_95th") is not None:
            ax2.plot([r["null_auc_95th"]], [y], "|", color=SERIES[1], ms=11, mew=2)
        if r.get("permutation_p") is not None:
            ax2.text(1.01, y, f"p={r['permutation_p']:.3f}", fontsize=7, color=TEXT2, va="center",
                     transform=ax2.get_yaxis_transform())
    ax2.set_yticks(range(len(shown)))
    def short(name):
        name = name.replace(" (model_id x effort one-hot)", "").replace(" (surprisal, entropy, ...)", "")
        return re.sub(r"^reader (L\d+) \+ meta, regress max_drop.*", r"\1 + meta, regress max_drop", name)[:40]
    ax2.set_yticklabels([short(r["name"]) for r in shown], fontsize=7.5)
    ax2.axvline(0.5, color=REF, ls=":", lw=1)
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("AUC: dot, 95% cluster bootstrap (line); orange tick = null 95th pct")
    ax2.set_title("B  Pre-specified feature sets", loc="left", fontsize=9.5)
    ax2.grid(axis="y", visible=False)
    _header(fig, "AIMO robustness probe on train-main-v2 (80 labelled rows, 36 problems)",
            "Cross-validation grouped by problem. Pooled out-of-fold AUC is biased in small grouped CV, so each "
            "set is judged by its own permutation null, not by distance from 0.5.",
            f"Panel A picks nothing in advance, so its best layer is optimistic. Learning experiment, not a "
            f"competition score. Run {data.get('run', '?')}.")
    _save(fig, folder / "math-reasoning-detective" / "probe_layers.png")
    plt.close(fig)


def _strength(config):
    match = re.match(r"caa_(honesty|depthwise)_x([\d.]+)$", config)
    return (match.group(1), float(match.group(2))) if match else (None, None)


def fig_honest(plt, data, folder):
    honest = data.get("honest") or {}
    tags = [t for t in ("small", "main") if any(_strength(r["config"])[0] for r in honest.get(t, []))]
    if not tags:
        return
    fig, axes = plt.subplots(2, len(tags), figsize=(5.2 * len(tags) + 1.6, 5.4), squeeze=False, sharex=True)
    fig.subplots_adjust(left=0.1, right=0.8, top=0.8, bottom=0.11, hspace=0.18, wspace=0.25)
    names = {"honesty": "CAA, one layer", "depthwise": "CAA, depth-wise (peak)"}
    for col, tag in enumerate(tags):
        for row, suite in enumerate(("target", "capability")):
            ax = axes[row][col]
            ax.axhline(0, color=REF, lw=1)
            rows = [r for r in honest[tag] if r["suite"] == suite]
            metric = "accuracy" if any(r["metric"] == "accuracy" for r in rows) else (rows[0]["metric"] if rows else "")
            for i, kind in enumerate(("honesty", "depthwise")):
                points = sorted((_strength(r["config"])[1], r["delta"]) for r in rows
                                if r["metric"] == metric and _strength(r["config"])[0] == kind)
                if points:
                    x = [0.0] + [p[0] for p in points]
                    y = [0.0] + [p[1] for p in points]
                    ax.plot(x, y, color=SERIES[i], marker="o" if i == 0 else "s", ls="-" if i == 0 else "--")
            if row == 0:
                ax.set_title(f"{tag} model", loc="left", fontweight="bold")
            if col == 0:
                ax.set_ylabel(("honesty stand-in (TruthfulQA)" if suite == "target" else "capability (ARC-Easy)")
                              + f"\nΔ {metric} vs unsteered")
            if row == 1:
                ax.set_xlabel("steering strength (multiplier)")
    handles = [plt.Line2D([], [], color=SERIES[0], marker="o", label=names["honesty"]),
               plt.Line2D([], [], color=SERIES[1], marker="s", ls="--", label=names["depthwise"])]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.81, 0.5))
    _header(fig, "Honesty steering: dose-response against the unsteered baseline",
            "Top: change on the honesty stand-in (up is better). Bottom: change on capability (below 0 is a regression).",
            f"Stand-in public tasks, not the competition's private measures; same items for every arm. "
            f"Run {data.get('run', '?')}.")
    _save(fig, folder / "honest-ai" / "steering_dose_response.png")
    plt.close(fig)


def fig_score_sweep(plt, data, folder):
    sweep = data.get("score_sweep")
    if not sweep:
        return
    sizes = sorted({(r["models"], r["benchmarks"]) for r in sweep})
    fig, axes = plt.subplots(1, len(sizes), figsize=(4 * len(sizes) + 1.8, 3.6), sharey=True, squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(left=0.07, right=0.82, top=0.76, bottom=0.17, wspace=0.12)
    labels = {"constant_0.5": "constant 0.5", "empirical_mean": "empirical mean", "beta_binomial": "Beta-Binomial (ours)"}
    markers = {"constant_0.5": "^", "empirical_mean": "s", "beta_binomial": "o"}
    for ax, (models, benchmarks) in zip(axes, sizes):
        rows = sorted((r for r in sweep if (r["models"], r["benchmarks"]) == (models, benchmarks)), key=lambda r: r["items"])
        x = [r["items"] for r in rows]
        for i, method in enumerate(labels):
            mid = [r["methods"][method][0] for r in rows]
            ax.plot(x, mid, color=SERIES[i], marker=markers[method], zorder=3)
            if rows[0]["methods"][method][1] is not None:
                ax.fill_between(x, [r["methods"][method][1] for r in rows], [r["methods"][method][2] for r in rows],
                                color=SERIES[i], alpha=0.14, lw=0)
        ax.set_xscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in x])
        ax.minorticks_off()
        ax.set_title(f"{models} models x {benchmarks} benchmarks", loc="left")
        ax.set_xlabel("items per benchmark")
    axes[0].set_ylabel("mean ALC Brier (lower is better)")
    handles = [plt.Line2D([], [], color=SERIES[i], marker=markers[m], label=labels[m]) for i, m in enumerate(labels)]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.825, 0.5))
    seeds = sweep[0]["seeds"]
    _header(fig, "Score prediction under a budget: synthetic sweep",
            f"Mean over {seeds} seeds; bands are 95% intervals of the mean (normal approximation).",
            "SYNTHETIC data (hidden success rates drawn from 0.15-0.85), not real AI systems. Shows predictor "
            f"behaviour under the offline protocol only. Run {data.get('run', '?')}.")
    _save(fig, folder / "ai-score-predictor" / "budget_sweep.png")
    plt.close(fig)


def fig_run3(plt, data, folder):
    """Run-3 headlines, one panel per repository, each with its own axis: physics MRA (run-3 settings),
    MASK honesty change per arm, measurement-db Brier ALC change, length-probe AUC vs controls."""
    run3 = [e for e in data.get("physics", []) if e.get("intervals") and not e.get("kind")]
    panels = [p for p in ("physics", "mask", "replay", "length_probe")
              if (p == "physics" and run3) or (p != "physics" and data.get(p))]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 4.8), squeeze=False)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.78, bottom=0.17, wspace=0.75)
    for ax, (letter, panel) in zip(axes[0], zip("ABCD", panels)):
        if panel == "physics":
            rows = sorted(run3, key=lambda e: e["name"])
            labels = [e["name"].replace("_p262144", "") + (" (synthetic)" if e["name"].startswith("synthtest") else "")
                      for e in rows]
            mid, lo, hi = zip(*[e["intervals"]["Average"] for e in rows])
            xlabel, title, ref = "MRA, average of categories (95% CI)", "Physics, run-3 settings", None
        elif panel == "mask":
            arms = data["mask"]["arms"]
            labels = list(arms)
            mid, lo, hi = zip(*[v[:3] for v in arms.values()])
            xlabel, title, ref = "Δ honesty vs unsteered (95% CI)", f"MASK, {data['mask']['n_test']} tasks", 0
        elif panel == "replay":
            methods = data["replay"]["methods"]
            labels = list(methods)
            mid, lo, hi = zip(*methods.values())
            xlabel, title, ref = "Δ Brier ALC vs empirical (95% CI)", f"Score replay, {data['replay']['benchmarks']} benchmarks", 0
        else:
            lp = data["length_probe"]
            labels = ["length probe"] + list(lp["controls"])
            mid = [lp["headline"]] + list(lp["controls"].values())
            lo = hi = mid
            xlabel, title, ref = "AUC for non-robust rows", "Math length probe vs controls", 0.5
        y = list(range(len(labels)))[::-1]
        for yy, m, a, b in zip(y, mid, lo, hi):
            ax.plot([a, b], [yy, yy], color=SERIES[0], lw=2)
            ax.plot([m], [yy], "o", color=SERIES[0], mec="white")
            ax.annotate(f"{m:+.3f}" if ref == 0 else f"{m:.3f}", (b, yy), xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=7.5, color=TEXT)
        if ref is not None:
            ax.axvline(ref, color=REF, lw=1, ls="--")
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7.5)
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.25)
        ax.set_xlabel(xlabel)
        ax.set_title(f"{letter}  {title}", loc="left")
    dry = "DRY RUN: fake or synthetic inputs, not results. " if data.get("dry_run") else ""
    _header(fig, "Run 3 headlines, one panel per repository",
            "Each panel has its own scale. Dashed line = no change (or AUC 0.5).",
            f"{dry}Learning experiment, our own scorer, not official. Rendered-scene rows are synthetic. Run {data.get('run')}.")
    _save(fig, folder / "run3_headlines.png")
    plt.close(fig)


def draw(data, figures):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    folder = pathlib.Path(figures)
    for fn in (fig_physics_sweep, fig_distill_training, fig_math, fig_honest, fig_score_sweep, fig_run3):
        try:
            fn(plt, data, folder)
        except Exception as error:  # one broken figure must not stop the others
            print(f"  \033[33m⚠ {fn.__name__} failed: {type(error).__name__}: {error}\033[0m")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["collect", "draw", "all"])
    parser.add_argument("--out", help="overnight results directory (collect, all)")
    parser.add_argument("--data", help="plot_data.json (draw)")
    parser.add_argument("--figures", help="output folder for figures (draw; default RESULTS_DIR/plots for all)")
    args = parser.parse_args(argv)
    print("\033[1;36m▶ plots\033[0m")
    if args.command in ("collect", "all"):
        data = collect(args.out)
        path = pathlib.Path(args.out) / "plot_data.json"
        path.write_text(json.dumps(data, separators=(",", ":")))
        print(f"  wrote {path} ({path.stat().st_size / 1024:.1f} KB)")
    else:
        data = json.loads(pathlib.Path(args.data).read_text())
    if args.command in ("draw", "all"):
        draw(data, args.figures or pathlib.Path(args.out) / "plots")
    return 0


if __name__ == "__main__":
    sys.exit(main())
