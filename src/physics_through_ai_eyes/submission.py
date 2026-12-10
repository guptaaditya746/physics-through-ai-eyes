"""CSV helpers for running one model prediction per QuantiPhy item."""
import csv
from pathlib import Path
from .answer_contract import requested_unit, quantity_allows_negative

TARGET_COLUMNS = {"ground_truth_posterior", "answer", "ground_truth", "gt"}


def load_questions(csv_path, video_dir):
    """Load question rows and resolve each video file without exposing target labels."""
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
        item_id = (row.get(id_column) or "").strip() or str(index)
        video_id = (row.get("video_id") or "").strip()
        question = (row.get("question") or row.get("raw_question") or "").strip()
        video_value = (row.get("video") or row.get("video_path") or "").strip()
        if not question or not video_id:
            raise ValueError(f"CSV row {index + 2} needs video_id and question")
        if item_id in seen:
            raise ValueError(f"Duplicate item id {item_id!r}")
        seen.add(item_id)
        for column, value in row.items():
            if column and column.casefold() in TARGET_COLUMNS and (value or "").strip():
                raise ValueError(
                    f"Input contains a non-empty target column {column!r}; "
                    "use only the answer-free competition template"
                )
        video = Path(video_value) if video_value else Path(f"{video_id}.mp4")
        if not video.is_absolute():
            video = root / video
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
            "expected_unit": requested_unit(question),
            "allow_negative": quantity_allows_negative(question),
            "category": category,
        })
    return output


def write_predictions_csv(predictions, output_path, model_name="learning-reproduction"):
    """Write predictions with the source template's columns and official prediction fields."""
    rows = list(predictions)
    if not rows:
        raise ValueError("No predictions to write")
    ids = [str(row.get("item_id", "")) for row in rows]
    if any(not item_id for item_id in ids) or len(set(ids)) != len(ids):
        raise ValueError("Predictions need unique non-empty item_id values")
    excluded = {"item_id", "video_path", "expected_unit", "allow_negative", "category"}
    source_columns = [
        key for key in rows[0]
        if key not in excluded and key not in {"parsed_value", "raw_response", "model"}
    ]
    columns = list(dict.fromkeys(source_columns + ["parsed_value", "raw_response", "model"]))
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            output = dict(row)
            if row.get("status") != "accepted":
                output["parsed_value"] = ""
            output["model"] = model_name
            writer.writerow(output)
    return str(path)
