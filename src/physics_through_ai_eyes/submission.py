"""CSV helpers for running one model prediction per QuantiPhy item.

The official test template has the columns
`id, video_id, video_source, video_type, fps, inference_type, question,
ground_truth_prior, depth_info, parsed_value`. Predictions are written back in that
layout (with `parsed_value` filled in) so the file matches the template. Raw model
text goes to a separate JSON-lines file, not into the submission CSV.
"""
import csv
import json
from pathlib import Path

from .answer_contract import canonical_unit, quantity_allows_negative, requested_unit

TARGET_COLUMNS = {"ground_truth_posterior", "answer", "ground_truth", "gt"}
UNIT_COLUMNS = ("expected_unit", "unit")


def _unit_for(row, question, row_number):
    """Use the unit stated in the question; fall back to an explicit unit column.

    Some published validation questions leave the unit out (for example
    "What is the orbital diameter of the Io model?"). Those rows need a `unit` or
    `expected_unit` column; the unit is never guessed.
    """
    try:
        return requested_unit(question)
    except ValueError:
        for column in UNIT_COLUMNS:
            unit = canonical_unit((row.get(column) or "").strip()) if row.get(column) else None
            if unit:
                return unit
        raise ValueError(
            f"CSV row {row_number}: the question states no unit and there is no "
            f"'unit' column. Add one or remove the row. Question: {question!r}"
        ) from None


def _match_ignoring_whitespace(path):
    """Find a file whose name equals `path`'s name apart from stray surrounding spaces.

    The published validation set contains a file named " captured_0041x.mp4" with a
    leading space, which an exact `<video_id>.mp4` lookup would miss.
    """
    if path.parent.is_dir():
        for candidate in path.parent.iterdir():
            if candidate.name.strip() == path.name.strip():
                return candidate
    return path


def load_questions(csv_path, video_dir, drop_label_columns=False):
    """Load question rows and resolve each video file.

    Label columns normally make the input invalid, because a prediction run must be
    answer-free. For validation data, `drop_label_columns=True` removes them from the
    rows (the model never sees them); score the output separately with the labels file.
    """
    source = Path(csv_path)
    root = Path(video_dir)
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("Input CSV must have a header")
        fieldnames = list(reader.fieldnames)
        rows = list(reader)
        if not rows:
            raise ValueError("Input CSV contains no questions")
    id_column = fieldnames[0]
    output = []
    seen = set()
    for index, row in enumerate(rows):
        row_number = index + 2
        item_id = (row.get(id_column) or "").strip() or str(index)
        video_id = (row.get("video_id") or "").strip()
        question = (row.get("question") or row.get("raw_question") or "").strip()
        video_value = (row.get("video") or row.get("video_path") or "").strip()
        if not question or not video_id:
            raise ValueError(f"CSV row {row_number} needs video_id and question")
        if item_id in seen:
            raise ValueError(f"Duplicate item id {item_id!r}")
        seen.add(item_id)
        for column in list(row):
            if column and column.casefold() in TARGET_COLUMNS:
                if drop_label_columns:
                    del row[column]
                elif (row[column] or "").strip():
                    raise ValueError(
                        f"Input contains a non-empty target column {column!r}; "
                        "use the answer-free template, or pass drop_label_columns "
                        "for validation data"
                    )
        video = Path(video_value) if video_value else Path(f"{video_id}.mp4")
        if not video.is_absolute():
            video = root / video
        if not video.exists():
            video = _match_ignoring_whitespace(video)
        inference_type = (row.get("inference_type") or "").strip().upper()
        video_type = (row.get("video_type") or "").strip().upper()
        category = ""
        if len(inference_type) >= 1 and len(video_type) >= 2:
            candidate = inference_type[0] + video_type[1]
            if candidate in {"S2", "D2", "S3", "D3"}:
                category = candidate
        output.append({
            **row,
            id_column: item_id,
            "item_id": item_id,
            "video_id": video_id,
            "video_path": str(video.resolve()),
            "question": question,
            "expected_unit": _unit_for(row, question, row_number),
            "allow_negative": quantity_allows_negative(question),
            "category": category,
        })
    return output


def write_predictions_csv(predictions, output_path, template_columns=None, journal_path=None):
    """Write the template's columns with `parsed_value` filled in; blank when invalid.

    `template_columns` is the input CSV's header (see `read_header`). Without it, the
    columns of the first prediction row are used. If `journal_path` is given, each
    row's raw response, status and attempt count are written there as JSON lines.
    """
    rows = list(predictions)
    if not rows:
        raise ValueError("No predictions to write")
    ids = [str(row.get("item_id", "")) for row in rows]
    if any(not item_id for item_id in ids) or len(set(ids)) != len(ids):
        raise ValueError("Predictions need unique non-empty item_id values")
    internal = {"item_id", "video_path", "expected_unit", "allow_negative", "category",
                "raw_response", "unit", "attempts", "status", "model"}
    if template_columns:
        columns = list(template_columns)
    else:
        columns = [key for key in rows[0] if key not in internal and key != "parsed_value"]
    if "parsed_value" not in columns:
        columns.append("parsed_value")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            output = dict(row)
            accepted = row.get("status") == "accepted" and row.get("parsed_value") is not None
            output["parsed_value"] = repr(float(row["parsed_value"])) if accepted else ""
            writer.writerow(output)
    if journal_path:
        journal = Path(journal_path)
        journal.parent.mkdir(parents=True, exist_ok=True)
        with journal.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps({
                    "item_id": row.get("item_id"),
                    "raw_response": row.get("raw_response"),
                    "status": row.get("status"),
                    "attempts": row.get("attempts"),
                }, ensure_ascii=False) + "\n")
    return str(path)


def read_header(csv_path):
    """Return the column names of a CSV, in order."""
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as handle:
        return next(csv.reader(handle))
