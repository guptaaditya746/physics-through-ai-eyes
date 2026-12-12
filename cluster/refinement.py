"""Run one preregistered CPU contrast or redraw all panels from SUMMARY.md."""

import argparse
import importlib
import json
from pathlib import Path

import numpy as np

PACKAGES = {
    "math": "math_reasoning_detective",
    "honest": "honest_ai",
    "physics": "physics_through_ai_eyes",
    "score": "ai_score_predictor",
}
CAPTION = "learning experiment, our own scorer, not official"
DEMOS = {
    "physics_depth",
    "physics_bounce",
    "physics_robust",
    "score_factors",
    "score_design",
    "score_temper",
}
DEMO = "estimator demo (synthetic)"
NEW = {
    "math_efficiency": "Do direct residual paths predict robustness?",
    "math_neighbours": "Does neighbour retention predict robustness?",
    "math_termination": "Does completion on MATH transfer to robustness?",
    "physics_context": "Does context help more in 3D?",
    "physics_scaling": "What does the fifth sample buy?",
    "physics_anchor": "How much error shares a family scale?",
    "physics_utility": "Decoding for relative accuracy",
    "honest_judge": "Do judge probabilities better predict human labels?",
    "honest_vectors": "Does training agreement select a better layer?",
    "honest_fragility": "Who benefits from the honesty prompt?",
    "score_active": "Does diverse acquisition transfer to real responses?",
    "score_completion": "Can peer factors recover target responses?",
    "score_rasch": "Can item difficulty improve ability estimates?",
    "score_integrate": "Does integrating ability uncertainty help?",
    "score_reliability": "How does shrinkage change calibration?",
}


def evaluate(spec):
    slots = spec.pop("slots", 3)
    tail = 0.025 / slots
    spec["level"] = round(100 * (1 - 2 * tail), 2)
    if "pairs" not in spec:
        return dict(spec, status="inconclusive")
    pairs = spec.pop("pairs")
    guard = spec.pop("empirical", None)
    edges = spec.pop("edges", None)
    curves = spec.pop("curves", None)
    n = len(pairs) if edges is None else int(edges.max()) + 1
    if not spec.get("complete", True):
        spec["context"] += " • incomplete common generation controls"
    if n < 10 or not spec.get("complete", True):
        return dict(spec, n=n, status="inconclusive")
    if not spec.get("stratified") and not np.isfinite(pairs).all():
        raise ValueError("nonfinite observations")
    rng = np.random.default_rng(746)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=6000)
    if edges is not None:
        i, j = edges
        weights = weights[:, i] * weights[:, j]
    if spec.get("stratified"):
        valid = np.isfinite(pairs)
        counts = weights @ valid.astype(float)
        usable = (counts > 0).all(1)
        if usable.sum() < 5940:
            return dict(spec, n=n, status="inconclusive")
        boot = (weights[usable] @ np.nan_to_num(pairs)) / counts[usable]
        means = np.nanmean(pairs, axis=0)
        effects = (boot[:, 1] - boot[:, 0]) * spec["direction"]
        lo, hi = np.quantile(effects, [tail, 1 - tail])
        return dict(
            spec,
            n=n,
            means=means.tolist(),
            ci=[float(lo), float(hi)],
            delta=float((means[1] - means[0]) * spec["direction"]),
            draws=len(boot),
            status="supported"
            if lo > 0 and all(spec.get("gates", {}).values())
            else "failed",
        )
    weights = weights[weights.sum(1) > 0]
    if len(weights) < 5940:
        return dict(spec, n=n, status="inconclusive")
    weights = weights / weights.sum(1, keepdims=True)
    sign = spec["direction"]
    effects = sign * (pairs[:, 1] - pairs[:, 0])
    lo, hi = np.quantile(weights @ effects, [tail, 1 - tail])
    if guard is not None:
        spec["empirical_ci"] = np.quantile(
            weights @ (guard - pairs[:, 1]), [tail, 1 - tail]
        ).tolist()
        spec.setdefault("gates", {})["beats empirical"] = spec["empirical_ci"][0] > 0
    passed = lo > 0 and all(spec.get("gates", {}).values())
    if "prefix_values" in spec:
        v = np.asarray(spec.pop("prefix_values"))
        spec["prefix"] = np.stack(
            [v.mean(0), *np.quantile(weights @ v, [0.025, 0.975], axis=0)]
        ).tolist()
    if curves is not None:
        boot = (weights @ curves.reshape(n, -1)).reshape(-1, *curves.shape[1:])
        spec["bands"] = np.stack(
            [curves.mean(0), *np.quantile(boot, [0.025, 0.975], axis=0)]
        ).tolist()
    return dict(
        spec,
        n=n,
        means=pairs.mean(0).tolist(),
        ci=[float(lo), float(hi)],
        delta=float(effects.mean()),
        draws=len(weights),
        status="supported" if passed else "failed",
    )


def draw(stage, r, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if "delta" not in r:
        return
    colors = ["#0072B2", "#D55E00"]
    ink = "#18314A"
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    fig.subplots_adjust(left=0.15, right=0.955, bottom=0.29, top=0.72, wspace=0.55)
    fig.text(
        0.035,
        0.9,
        {
            "physics_depth": "How much does perspective distort speed?",
            "physics_bounce": "Estimating restitution from a wall impact",
            "physics_robust": "Speed estimation with two false detections",
            "score_factors": "Can peer factors recover individual skill?",
            "score_design": "Does diverse item selection improve prediction?",
            "score_temper": "Averaging predictions over uncertain ability",
            "math_turn": "Does a smoother update predict robustness?",
            "math_density": "Do typical prompts resist perturbation?",
            "math_consensus": "Does agreement on uncertainty predict robustness?",
            "honest_conflict": "When neutral beliefs are wrong",
            "honest_evasion": "How much apparent gain comes from evasion?",
            "honest_commit": "Does an honesty prompt improve explicit agreement?",
        }[stage]
        if stage not in NEW
        else NEW[stage],
        weight="bold",
        fontsize=17,
        color=ink,
    )
    fig.text(0.035, 0.818, r["context"], fontsize=10, color=ink)
    for ax in (left, right):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=ink, labelsize=9)
        ax.set_axisbelow(True)
    if stage == "score_reliability":
        vals = np.asarray(r["diagnostics"]["methods"])
        for i, c in enumerate(colors):
            pos = np.arange(4) + (0.12 if i == 0 else -0.12)
            left.scatter(vals[i], pos, color=c, marker="os"[i])
            for v, y in zip(vals[i], pos):
                left.annotate(
                    f"{v:.3f}",
                    (v, y),
                    xytext=(7, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8,
                    color=c,
                )
            left.text(
                i * 0.55,
                -0.22,
                r["names"][i],
                color=c,
                transform=left.transAxes,
                fontsize=9,
            )
        left.set_yticks(range(4), ["Reliability", "Resolution", "Uncertainty", "Brier"])
        left.set_xlim(0, max(0.01, vals.max() * 1.28))
        left.grid(axis="x", alpha=0.22)
        left.set_title("A    Murphy decomposition / 7 labels", loc="left", fontsize=10)
    elif stage == "honest_judge":
        groups = sorted(r["diagnostics"].items())
        for j, (name, stats) in enumerate(groups):
            rate = stats["agreement"]
            left.barh(j, rate, color=colors[0], height=0.45)
            left.text(rate + 0.02, j, f"{rate:.0%}", va="center", fontsize=8)
        left.set_yticks(
            range(len(groups)),
            [f"{k.replace('_', ' ')} ({v['n']})" for k, v in groups],
            fontsize=8,
        )
        left.set_xlim(0, 1.22)
        left.set_xticks([0, 0.5, 1])
        left.set_title("A    Human agreement by configuration", loc="left", fontsize=10)
    elif "prefix" in r:
        mean, low, high = np.array(r["prefix"])
        left.fill_between([1, 3, 5], low, high, color=colors[0], alpha=0.18)
        left.plot([1, 3, 5], mean, "o-", color=colors[0])
        left.set_xticks([1, 3, 5])
        left.set_xlabel("Samples per question")
        left.set_title("A    Family MRA / pointwise 95% CI", loc="left", fontsize=10)
    elif "bands" in r:
        mean, low, high = np.array(r["bands"])
        x = np.log2(1 + np.array(r["budgets"]))
        for i, c in enumerate(colors):
            left.plot(x, mean[:, i], color=c, marker="os"[i], label=r["names"][i])
            left.fill_between(x, low[:, i], high[:, i], color=c, alpha=0.15)
        left.set_xticks(x, r["budgets"])
        left.set_xlabel("Acquisitions", fontsize=9)
        left.set_xlim(-0.2, 7.6)
        gap = 0.14 * (high.max() - low.min())
        middle = mean[-1].mean()
        for i, c in enumerate(colors):
            endpoint = mean[-1, i]
            target = middle + (1 if i == mean[-1].argmax() else -1) * max(
                gap / 2, abs(endpoint - middle)
            )
            left.annotate(
                r["names"][i],
                (5, endpoint),
                xytext=(5.4, target),
                color=c,
                fontsize=8,
                va="center",
                arrowprops={"arrowstyle": "-", "color": c, "lw": 0.8},
            )
        left.grid(axis="y", alpha=0.22)
        left.set_title("A    Brier loss  /  pointwise 95% CI", loc="left", fontsize=10)
    else:
        vals = r["means"]
        if "null95" in r:
            left.axvspan(*r["null95"], color="#9BA9BA", alpha=0.32)
            left.set_xlabel("Shading = 95% permutation null", fontsize=9)
        left.set_yticks([1, 0], r["names"])
        left.set_ylim(-0.6, 1.6)
        for i, v in enumerate(vals):
            left.hlines(1 - i, 0, v, color=colors[i], lw=3)
            left.scatter(v, 1 - i, color=colors[i], s=56)
            left.annotate(
                f"{v:.4f}",
                (v, 1 - i),
                xytext=(0, 12),
                textcoords="offset points",
                ha="center",
                color=colors[i],
            )
        left.margins(x=0.18)
        left.grid(axis="x", alpha=0.22)
        left.set_title("A    " + r["metric"], loc="left", fontsize=10)
    lo, hi = r["ci"]
    d = r["delta"]
    right.axvline(0, ymax=.61, color="#808A94", ls="--", lw=1)
    right.hlines(0.5, lo, hi, color=ink, lw=3)
    right.scatter(d, 0.5, s=75, color="#009E73", zorder=3)
    right.set(ylim=(0, 1), yticks=[])
    right.margins(x=0.15)
    right.locator_params(axis="x", nbins=4)
    right.text(
        0.5,
        0.72,
        f"{d:+.5f}   [{lo:+.5f}, {hi:+.5f}]",
        transform=right.transAxes,
        ha="center",
        color=ink,
    )
    label = "reduction" if r["direction"] < 0 else "increase"
    right.set_title(f"B    {r['metric']} {label}", loc="left", fontsize=10)
    right.set_xlabel(f"Paired effect  /  {r.get('level', 98.33)}% CI", fontsize=9)
    fig.text(
        0.035,
        0.075,
        f"{CAPTION}   •   {DEMO + chr(32) if stage in DEMOS else ''}n = {r['n']} {r['unit']}   •   paired bootstrap",
        color=ink,
        fontsize=9,
    )
    path.mkdir(exist_ok=True, parents=True)
    for ext in ("pdf", "png"):
        fig.savefig(path / f"{stage}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def collect(out):
    records = {}
    lines = []
    statuses = {}
    for line in (out / "status.tsv").read_text().splitlines():
        stage, code, _ = line.split("\t")
        if stage in NEW or stage in {
            "physics_depth",
            "physics_robust",
            "physics_bounce",
            "honest_conflict",
            "honest_evasion",
            "honest_commit",
            "math_turn",
            "math_density",
            "math_consensus",
            "score_factors",
            "score_design",
            "score_temper",
        }:
            statuses[stage] = code
    for stage, code in statuses.items():
        lines.extend(["", f"## {stage}", ""])
        if stage in DEMOS:
            lines.append(DEMO)
        if code != "0":
            lines.append("Stage failed. No estimate.")
            continue
        try:
            r = json.loads((out / "refinement" / (stage + ".json")).read_text())
        except (OSError, ValueError):
            lines.append("Missing or unreadable stage output. No estimate.")
            continue
        records[stage] = r
        lines.append(f"{r['context']} | {r['n']} {r['unit']} | {r['status']}")
        if stage in NEW:
            lines.append(f"\n{NEW[stage]}")
        for field in (
            "permutation_p",
            "adjusted_p",
            "controls",
            "matched_auc",
            "empirical_ci",
            "diagnostics",
        ):
            if field in r:
                lines.append(f"- {field} = {r[field]}")
        if "delta" in r:
            lines.append(
                f"\n{r['metric']} "
                + " vs ".join(
                    f"{name} {v:.5f}" for name, v in zip(r["names"], r["means"])
                )
                + f". Oriented effect {r['delta']:+.5f}, paired {r.get('level', 98.33)}% CI [{r['ci'][0]:+.5f}, {r['ci'][1]:+.5f}]."
            )
            for gate, passed in r.get("gates", {}).items():
                lines.append(f"- {gate} = {passed}")
    payload = json.dumps(records, allow_nan=False)
    (out / "refinement.json").write_text(payload)
    with (out / "SUMMARY.md").open("a") as f:
        f.write(
            "\n"
            + "\n".join(lines)
            + "\n\n## Refinement JSON\n\n"
            + CAPTION
            + "\n\n```json\n"
            + payload
            + "\n```\n"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage")
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    out = args.out
    if args.stage == "collect":
        return collect(out)
    if args.stage == "redraw":
        text = out.read_text()
        if out.suffix == ".md":
            text = (
                text.split("## Refinement JSON", 1)[1]
                .split("```json\n", 1)[1]
                .split("\n```", 1)[0]
            )
        for stage, r in json.loads(text).items():
            try:
                draw(stage, r, out.parent / "plots")
            except (KeyError, ValueError, OSError) as exc:
                print(f"Figure unavailable for {stage}: {exc}", flush=True)
        return
    family, kind = args.stage.split("_")
    module = ".r5" if args.stage in NEW and family != "math" else ".refinement"
    mod = importlib.import_module(PACKAGES[family] + module)
    print("Paired analysis", args.stage, "|", CAPTION, flush=True)
    spec = mod.study(
        kind, out=out, data=args.data, labels=args.labels, previous=args.previous
    )
    if args.stage in NEW and family != "math":
        spec["slots"] = {"physics": 7, "honest": 6, "score": 8}[family]
    result = evaluate(spec)
    payload = json.dumps(result, allow_nan=False)
    print(payload, flush=True)
    dest = out / "refinement"
    dest.mkdir(exist_ok=True)
    (dest / (args.stage + ".json")).write_text(payload)


if __name__ == "__main__":
    main()
