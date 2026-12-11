"""Explain lost points in a QuantiPhy validation run: invalid rows, worst rows, and bias.

Reads the files `kaggle/run_validation.py` leaves in a run directory:
`validation_prepared.csv` (questions + labels) and `predictions.journal.jsonl` (raw model
answers). For every row it decides one outcome:

* ``missing``   no journal entry (the run stopped early),
* ``error``     inference raised (bad video, too-long prompt, ...),
* ``rejected``  the model answered but the answer contract refused it; the parser is run
                again on the raw text to say *why* (no unit, wrong unit, prose, ...),
* ``zero``      accepted, but the value is 0 (the official metric scores this as 0),
* ``scored``    a usable number; its MRA and pred/truth ratio are reported.

It also prints the most-wrong scored rows and, per category, the median of
log10(prediction / truth), which shows whether a model systematically over- or
under-estimates. Our own scorer, not the official evaluator.

Usage:  python -m physics_through_ai_eyes.inspect_rows RUN_DIR [RUN_DIR ...] [--worst 10]
Writes ``inspection.md`` and ``inspection.json`` into each run directory.
"""
import argparse
import csv
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

from .answer_contract import parse_answer, requested_unit, canonical_unit
from .mra import row_mra

LABEL_COLUMN = "ground_truth_posterior"

if os.environ.get("NO_COLOR") or not sys.stdout.isatty() and not os.environ.get("FORCE_COLOR"):
    RED = YEL = GRN = CYN = DIM = BLD = OFF = ""
else:
    RED, YEL, GRN, CYN, DIM, BLD, OFF = ("\033[31m", "\033[33m", "\033[32m", "\033[36m",
                                         "\033[2m", "\033[1m", "\033[0m")


def _float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _category(row):
    inference_type = str(row.get("inference_type", "")).strip().upper()
    video_type = str(row.get("video_type", "")).strip().upper()
    if inference_type and len(video_type) >= 2:
        candidate = inference_type[0] + video_type[1]
        if candidate in {"S2", "D2", "S3", "D3"}:
            return candidate
    return ""


def _expected_unit(row):
    try:
        return requested_unit(row.get("question", ""))
    except ValueError:
        unit = (row.get("unit") or row.get("expected_unit") or "").strip()
        return canonical_unit(unit) if unit else None


def rejection_reason(raw, expected_unit, require_unit=True):
    """Re-run the answer contract on a raw answer and return the parser's message."""
    text = str(raw or "").strip()
    if not text:
        return "empty response"
    if not expected_unit:
        return "question states no unit"
    try:
        parse_answer(text, expected_unit, require_unit=require_unit)
    except ValueError as error:
        return str(error)
    # The journal keeps the last attempt's text; generation checks happen before parsing.
    return "answer parses; refused for token limit or missing EOS"


def read_labels(path):
    """Return [(item_id, row)] in file order, using the same id rule as `load_questions`."""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        id_column = reader.fieldnames[0]
        out = []
        for index, row in enumerate(reader):
            item_id = (row.get(id_column) or "").strip() or str(index)
            out.append((item_id, row))
    return out


def read_journal(path):
    """Last entry per item_id wins (a resumed run may append twice)."""
    entries = {}
    path = Path(path)
    if not path.exists():
        return entries
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            entries[str(entry.get("item_id"))] = entry
    return entries


def inspect_run(run_dir, worst=10, require_unit=None):
    """Classify every validation row of one run; return a JSON-able report."""
    run = Path(run_dir)
    labels = read_labels(run / "validation_prepared.csv")
    journal = read_journal(run / "predictions.journal.jsonl")
    if require_unit is None:  # strict runs are marked in settings.json (new runs) or the dir name
        settings = {}
        if (run / "settings.json").exists():
            settings = json.loads((run / "settings.json").read_text(encoding="utf-8"))
        require_unit = bool(settings.get("QUANTIPHY_STRICT")) or "strict" in run.name
    rows = []
    for item_id, label in labels:
        truth = _float(label.get(LABEL_COLUMN))
        entry = journal.get(item_id)
        unit = _expected_unit(label)
        record = {
            "item_id": item_id, "video_id": label.get("video_id", "").strip(),
            "category": _category(label), "question": label.get("question", ""),
            "truth": truth, "unit": unit,
            "raw": (entry or {}).get("raw_response", ""),
            "prediction": _float((entry or {}).get("parsed_value")),
        }
        if entry is None:
            record["outcome"], record["reason"] = "missing", "no journal entry"
        elif str(entry.get("status", "")).startswith("error"):
            record["outcome"], record["reason"] = "error", entry["status"]
        elif entry.get("status") != "accepted" or record["prediction"] is None:
            record["outcome"] = "rejected"
            record["reason"] = rejection_reason(record["raw"], unit, require_unit=require_unit)
        elif record["prediction"] == 0:
            record["outcome"], record["reason"] = "zero", "model answered 0"
        else:
            record["outcome"], record["reason"] = "scored", ""
            if truth and truth > 0:
                record["mra"] = row_mra(record["prediction"], truth)
                record["log10_ratio"] = math.log10(abs(record["prediction"]) / truth)
        rows.append(record)

    outcomes = Counter(r["outcome"] for r in rows)
    reasons = Counter(r["reason"] for r in rows if r["outcome"] in {"error", "rejected", "zero", "missing"})
    scored = [r for r in rows if "mra" in r]
    bias = {}
    for category in ("S2", "D2", "S3", "D3"):
        ratios = sorted(r["log10_ratio"] for r in scored if r["category"] == category)
        if ratios:
            mid = len(ratios) // 2
            median = ratios[mid] if len(ratios) % 2 else (ratios[mid - 1] + ratios[mid]) / 2
            bias[category] = {"n": len(ratios), "median_log10_ratio": median,
                              "over": sum(x > 0 for x in ratios), "under": sum(x < 0 for x in ratios)}
    worst_rows = sorted(scored, key=lambda r: (r["mra"], -abs(r["log10_ratio"])))[:worst]
    return {
        "run": run.name, "rows": len(rows), "require_unit": require_unit,
        "outcomes": dict(outcomes), "reasons": dict(reasons.most_common()),
        "bias": bias,
        "invalid": [r for r in rows if r["outcome"] != "scored"],
        "worst": worst_rows,
    }


def _short(text, width):
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[: width - 1] + "…"


def to_markdown(report):
    lines = [f"# Row inspection: {report['run']}", "",
             f"{report['rows']} rows; bare numbers {'rejected' if report['require_unit'] else 'accepted'}. "
             "Our scorer, not the official evaluator.", "",
             "| outcome | rows |", "| --- | --- |"]
    lines += [f"| {k} | {v} |" for k, v in sorted(report["outcomes"].items())]
    lines += ["", "## Why rows were lost", "", "| reason | rows |", "| --- | --- |"]
    lines += [f"| {_short(k, 90)} | {v} |" for k, v in report["reasons"].items()] or ["| (none) | 0 |"]
    lines += ["", "## Bias of scored rows (median log10 prediction/truth; 0 = unbiased, +0.3 = 2x too big)", "",
              "| category | n | median log10 ratio | over | under |", "| --- | --- | --- | --- | --- |"]
    for category, b in report["bias"].items():
        lines.append(f"| {category} | {b['n']} | {b['median_log10_ratio']:+.2f} | {b['over']} | {b['under']} |")
    lines += ["", "## Invalid rows", "", "| id | cat | video | outcome | raw answer | reason | question |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in report["invalid"]:
        lines.append(f"| {r['item_id']} | {r['category']} | {r['video_id']} | {r['outcome']} | "
                     f"`{_short(r['raw'], 40)}` | {_short(r['reason'], 60)} | {_short(r['question'], 70)} |")
    lines += ["", "## Most-wrong scored rows", "", "| id | cat | prediction | truth | unit | MRA | question |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in report["worst"]:
        lines.append(f"| {r['item_id']} | {r['category']} | {r['prediction']:g} | {r['truth']:g} | {r['unit']} | "
                     f"{r['mra']:.1f} | {_short(r['question'], 70)} |")
    return "\n".join(lines) + "\n"


def print_report(report):
    o = report["outcomes"]
    print(f"\n{BLD}{CYN}━━ {report['run']} ━━{OFF}  {report['rows']} rows  "
          f"{GRN}scored {o.get('scored', 0)}{OFF}  {RED}rejected {o.get('rejected', 0)}  error {o.get('error', 0)}  "
          f"zero {o.get('zero', 0)}  missing {o.get('missing', 0)}{OFF}")
    if report["reasons"]:
        print(f"{YEL}  why rows were lost:{OFF}")
        for reason, count in report["reasons"].items():
            print(f"    {count:4d} × {_short(reason, 100)}")
    if report["bias"]:
        print(f"{YEL}  bias (median log10 pred/truth; +0.30 means 2x too big):{OFF}")
        for category, b in report["bias"].items():
            colour = GRN if abs(b["median_log10_ratio"]) < 0.1 else RED
            print(f"    {category}: {colour}{b['median_log10_ratio']:+.2f}{OFF}  over {b['over']:3d} / under {b['under']:3d}  (n={b['n']})")
    for r in report["invalid"][:15]:
        print(f"  {RED}✘{OFF} {r['item_id']:>4} {r['category']:2} {DIM}{_short(r['video_id'], 22):22}{OFF} "
              f"raw={_short(repr(r['raw']), 30):30} {YEL}{_short(r['reason'], 55)}{OFF}")
    if len(report["invalid"]) > 15:
        print(f"  {DIM}... {len(report['invalid']) - 15} more invalid rows in inspection.md{OFF}")
    for r in report["worst"][:5]:
        print(f"  {YEL}▼{OFF} {r['item_id']:>4} {r['category']:2} pred {r['prediction']:<10g} truth {r['truth']:<10g} "
              f"{r['unit'] or '':6} MRA {r['mra']:.1f}  {DIM}{_short(r['question'], 60)}{OFF}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dirs", nargs="+", help="Run directories made by kaggle/run_validation.py")
    parser.add_argument("--worst", type=int, default=10, help="How many most-wrong scored rows to list")
    args = parser.parse_args(argv)
    found = 0
    for run_dir in args.run_dirs:
        run = Path(run_dir)
        if not (run / "validation_prepared.csv").exists():
            print(f"{YEL}skip {run}: no validation_prepared.csv{OFF}")
            continue
        report = inspect_run(run, worst=args.worst)
        (run / "inspection.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        (run / "inspection.md").write_text(to_markdown(report), encoding="utf-8")
        print_report(report)
        print(f"  {DIM}wrote {run / 'inspection.md'}{OFF}")
        found += 1
    if not found:
        print(f"{RED}no run directory could be inspected{OFF}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
