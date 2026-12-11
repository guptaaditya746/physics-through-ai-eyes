"""Build a video-disjoint pseudo-label training set for a distillation learning experiment.

Teacher: ComTrackB's published frozen predictions (`1.Code/outputs/predictions-FROZEN.json`,
https://github.com/SuperCuteCC/ComTrackB). They are a team's MODEL OUTPUTS on the QuantiPhy
test questions, not ground truth. Questions: the official QuantiPhy test parquet
(PaulineLi/QuantiPhy, CC BY 4.0). Teacher id N is row N of that parquet (1-based); the
builder checks that every teacher row's video_id matches before using it.

Leakage rule: all 24 validation videos are in the teacher's pool (docs/overlap-audit.md).
Variants of one scene share a *family* (``captured_0013``, ``captured_0013s`` and
``captured_0013x``; ``simulation_0034`` and ``simulation_0034_segmented``), so the default
drops every row whose video FAMILY appears in the validation set, which is stricter than
dropping exact video ids. Nothing downloaded here is committed to the repository.

Usage (paths to files downloaded at run time):
  python -m physics_through_ai_eyes.distill_set --test-parquet test_dataset.parquet \
      --teacher-json predictions-FROZEN.json --validation-csv validation_dataset.csv \
      --video-dir quantiphy-test --out-json distill_train.json
"""
import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

from .answer_contract import parse_answer, quantity_allows_negative, requested_unit

_FAMILY = re.compile(r"^([a-z]+_\d+)")


def video_family(video_id):
    """'captured_0013x' -> 'captured_0013'; 'simulation_0034_segmented' -> 'simulation_0034'."""
    text = str(video_id).strip().lower()
    match = _FAMILY.match(text)
    return match.group(1) if match else text


def format_answer(value, unit):
    """At most 6 significant digits, the answer contract's limit."""
    return f"{float(value):.6g} {unit}"


def build_rows(questions, teacher, validation_video_ids, video_dir, exclude="family"):
    """Join questions with teacher values, drop leaking rows, return (rows, report).

    `questions`: list of dicts with video_id, question, fps (row order = teacher id - 1).
    `teacher`: list of dicts with id, video_id, parsed_value.
    `exclude`: "family" (default, strict), "video" (exact id), or "none" (contaminated; only
    for a deliberate leakage comparison).
    """
    if exclude not in {"family", "video", "none"}:
        raise ValueError("exclude must be family, video or none")
    validation_videos = {str(v).strip() for v in validation_video_ids}
    validation_families = {video_family(v) for v in validation_videos}
    report = Counter()
    rows = []
    teacher_by_id = {}
    for entry in teacher:
        key = str(entry.get("id")).strip()
        if key in teacher_by_id:
            raise ValueError(f"duplicate teacher id {key}")
        teacher_by_id[key] = entry
    for index, question_row in enumerate(questions):
        report["questions"] += 1
        item_id = str(index + 1)
        video_id = str(question_row["video_id"]).strip()
        entry = teacher_by_id.get(item_id)
        if entry is None:
            report["dropped_no_teacher_row"] += 1
            continue
        if str(entry.get("video_id", "")).strip() != video_id:
            raise ValueError(f"teacher id {item_id} is for video {entry.get('video_id')!r}, "
                             f"question row is for {video_id!r}: the id join is wrong")
        if exclude == "family" and video_family(video_id) in validation_families:
            report["dropped_validation_family"] += 1
            continue
        if exclude in {"family", "video"} and video_id in validation_videos:
            report["dropped_validation_video"] += 1
            continue
        question = str(question_row["question"]).strip()
        try:
            unit = requested_unit(question)
        except ValueError:
            report["dropped_question_without_unit"] += 1
            continue
        value = entry.get("parsed_value")
        try:
            value = float(value)
        except (TypeError, ValueError):
            report["dropped_teacher_blank"] += 1
            continue
        if not math.isfinite(value) or value == 0:
            report["dropped_teacher_zero_or_nonfinite"] += 1
            continue
        answer = format_answer(value, unit)
        try:
            parse_answer(answer, unit, allow_negative=quantity_allows_negative(question))
        except ValueError:
            report["dropped_teacher_fails_contract"] += 1
            continue
        rows.append({
            "item_id": f"test-{item_id}",
            "video_id": video_id,
            "family": video_family(video_id),
            "video_path": str(Path(video_dir) / f"{video_id}.mp4"),
            "question": question,
            "answer": answer,
            "fps": question_row.get("fps"),
            "prior": question_row.get("prior", question_row.get("ground_truth_prior")),
            "depth_info": question_row.get("depth_info"),
            "category": (str(question_row.get("inference_type", ""))[:1]
                         + str(question_row.get("video_type", ""))[1:2]).upper(),
            "label_source": "pseudo-label: ComTrackB predictions-FROZEN (model output, not ground truth)",
        })
    report["kept"] = len(rows)
    report["kept_videos"] = len({r["video_id"] for r in rows})
    leaked = {r["video_id"] for r in rows} & validation_videos
    leaked_families = {r["family"] for r in rows} & validation_families
    report["kept_validation_videos"] = len(leaked)
    report["kept_validation_families"] = len(leaked_families)
    if exclude == "family" and leaked_families:
        raise AssertionError(f"validation families leaked into training: {sorted(leaked_families)[:5]}")
    if exclude == "video" and leaked:
        raise AssertionError(f"validation videos leaked into training: {sorted(leaked)[:5]}")
    report["exclude"] = exclude
    return rows, dict(report)


def read_questions(path):
    path = Path(path)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq  # only needed for the official parquet
        return pq.read_table(path).to_pylist()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_teacher(path):
    path = Path(path)
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    with path.open(encoding="utf-8-sig", newline="") as handle:  # teacher-FROZEN.csv layout
        return list(csv.DictReader(handle))


def read_validation_video_ids(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return {row["video_id"].strip() for row in csv.DictReader(handle)}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build a video-disjoint pseudo-label set.")
    parser.add_argument("--test-parquet", required=True, help="Official test questions (parquet or CSV)")
    parser.add_argument("--teacher-json", required=True, help="predictions-FROZEN.json or teacher-FROZEN.csv")
    parser.add_argument("--validation-csv", required=True, help="validation_dataset.csv (only video_id is read)")
    parser.add_argument("--video-dir", required=True, help="Directory holding <video_id>.mp4 test videos")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--exclude", default="family", choices=["family", "video", "none"])
    parser.add_argument("--check-videos", action="store_true", help="Drop rows whose video file is missing")
    args = parser.parse_args(argv)

    rows, report = build_rows(read_questions(args.test_parquet), read_teacher(args.teacher_json),
                              read_validation_video_ids(args.validation_csv), args.video_dir,
                              exclude=args.exclude)
    if args.check_videos:
        before = len(rows)
        rows = [r for r in rows if Path(r["video_path"]).is_file()]
        report["dropped_video_file_missing"] = before - len(rows)
        report["kept"] = len(rows)
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    out.with_suffix(".report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\033[1;36m━━ distillation set ━━\033[0m (pseudo-labels from ComTrackB, NOT ground truth)")
    for key, value in report.items():
        colour = "\033[33m" if key.startswith("dropped") else "\033[32m" if key.startswith("kept") else ""
        print(f"  {colour}{key:34s} {value}\033[0m")
    by_category = Counter(r["category"] for r in rows)
    print("  per category:", dict(sorted(by_category.items())))
    print(f"  wrote {out}")
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
