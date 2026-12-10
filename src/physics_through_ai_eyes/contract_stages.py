"""Kedro nodes for the strict answer contract."""
from .answer_contract import parse_answer


def validate_answer_record(record):
    parsed = parse_answer(
        record["answer"],
        record["expected_unit"],
        allow_negative=record.get("allow_negative", True),
    )
    return {**parsed, "video_id": record.get("video_id")}


def validation_report(parsed):
    return {
        **parsed,
        "status": "format and unit validated; numerical accuracy is not established",
    }
