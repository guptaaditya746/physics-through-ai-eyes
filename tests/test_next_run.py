"""CPU-only checks for the pieces added for the next cluster run (no model, no video)."""
import csv
import json

import pytest

from physics_through_ai_eyes import inference_cli, model_inference
from physics_through_ai_eyes.distill_set import build_rows, format_answer, video_family
from physics_through_ai_eyes.inspect_rows import inspect_run, to_markdown
from physics_through_ai_eyes.prompting import build_messages, context_prefix, record_context
from physics_through_ai_eyes.trackb_plan import INFERENCE
from physics_through_ai_eyes.training import loss_summary, planned_optimizer_steps


# ---------------------------------------------------------------- inference flags
def _args(*extra):
    return inference_cli.build_parser().parse_args(
        ["--questions-csv", "q.csv", "--video-dir", "v", "--output-csv", "o.csv", *extra])


def test_flag_defaults_are_the_recipe():
    args = _args()
    assert args.frames == INFERENCE["frames"] == 32
    assert args.max_pixels == INFERENCE["max_pixels"] == 262144
    assert args.with_context is False


def test_flags_parse_and_reject_bad_values():
    args = _args("--frames", "48", "--max-pixels", "524288", "--with-context")
    assert (args.frames, args.max_pixels, args.with_context) == (48, 524288, True)
    for bad in (["--frames", "15"], ["--frames", "0"], ["--max-pixels", "-1"]):
        with pytest.raises(SystemExit):
            _args(*bad)


def test_predict_rows_passes_frames_pixels_and_context(monkeypatch, tmp_path):
    seen = {}

    def fake_load_video(path, *, frame_count, max_pixels, native_fps=None):
        seen.update(frame_count=frame_count, max_pixels=max_pixels)
        return {"frames": None, "metadata": {}}

    def fake_generate(model, processor, clip, question, *, extra="", max_new_tokens=64, context=""):
        seen["context"] = context
        return {"raw": "2.5 m", "new_tokens": 3, "ended_with_eos": True}

    monkeypatch.setattr(model_inference, "load_video", fake_load_video)
    monkeypatch.setattr(model_inference, "_generate_once", fake_generate)
    row = {"item_id": "1", "video_path": "x.mp4", "question": "How long is the boat in meters?",
           "expected_unit": "m", "allow_negative": False, "ground_truth_prior": "length of car = 4.2m",
           "depth_info": ""}
    out = model_inference.predict_rows([row], None, None, journal_path=tmp_path / "j.jsonl",
                                       frames=48, max_pixels=524288, with_context=True)
    assert out[0]["parsed_value"] == 2.5
    assert seen == {"frame_count": 48, "max_pixels": 524288, "context": "Given that length of car = 4.2m. "}

    seen.clear()
    model_inference.predict_rows([dict(row, item_id="2")], None, None)
    assert seen["frame_count"] == INFERENCE["frames"] and seen["context"] == ""


# ---------------------------------------------------------------- context prefix
def test_context_prefix_matches_official_format():
    assert context_prefix("length of boat = 3.62m", None) == "Given that length of boat = 3.62m. "
    text = context_prefix("speed = 1.5 m/s", "t=0s, d = 11.8 m")
    assert text.startswith("Given that speed = 1.5 m/s. Additionally, you have the following information")
    assert text.endswith("t=0s, d = 11.8 m. ")
    assert context_prefix(float("nan"), "nan") == "" and context_prefix(None, "  ") == ""
    assert record_context({"prior": "a = 1 m"}) == "Given that a = 1 m. "


def test_context_goes_before_the_question():
    message = build_messages("What is the width in meters?", context="Given that a = 1 m. ")
    text = message[1]["content"][1]["text"]
    assert text.startswith("Given that a = 1 m. What is the width in meters?")
    plain = build_messages("What is the width in meters?")[1]["content"][1]["text"]
    assert plain.startswith("What is the width")  # default unchanged


# ---------------------------------------------------------------- invalid-row inspector
def _write_run(tmp_path, journal):
    run = tmp_path / "base_bare_bf16"
    run.mkdir()
    with (run / "validation_prepared.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["", "video_id", "video_type", "inference_type", "question", "ground_truth_posterior", "unit"])
        writer.writerow(["0", "v1", "S2MC", "SS", "How long is it in meters?", "10", ""])
        writer.writerow(["1", "v1", "S2MC", "SS", "How wide is it in meters?", "10", ""])
        writer.writerow(["2", "v2", "D3MC", "DS", "How fast in m/s?", "2", ""])
        writer.writerow(["3", "v2", "D3MC", "DS", "How fast now in m/s?", "2", ""])
        writer.writerow(["4", "v3", "S2MC", "SS", "Height in cm?", "5", ""])
        writer.writerow(["5", "v3", "S2MC", "SS", "Depth in cm?", "5", ""])
    with (run / "predictions.journal.jsonl").open("w") as handle:
        for entry in journal:
            handle.write(json.dumps(entry) + "\n")
    return run


def test_inspector_classifies_and_explains(tmp_path):
    run = _write_run(tmp_path, [
        {"item_id": "0", "raw_response": "20 m", "parsed_value": 20.0, "status": "accepted"},
        {"item_id": "1", "raw_response": "3.1 cm", "parsed_value": None, "status": "invalid answer; leave prediction blank"},
        {"item_id": "2", "raw_response": "", "parsed_value": None, "status": "error: FileNotFoundError: x"},
        {"item_id": "3", "raw_response": "0 m/s", "parsed_value": 0.0, "status": "accepted"},
        {"item_id": "4", "raw_response": "5 cm", "parsed_value": 5.0, "status": "accepted"},
        # row 5 missing: run stopped early
    ])
    report = inspect_run(run)
    assert report["require_unit"] is False
    assert report["outcomes"] == {"scored": 2, "rejected": 1, "error": 1, "zero": 1, "missing": 1}
    rejected = [r for r in report["invalid"] if r["outcome"] == "rejected"][0]
    assert "Expected m, received cm" in rejected["reason"]
    assert report["bias"]["S2"]["n"] == 2 and report["bias"]["S2"]["over"] == 1
    assert report["worst"][0]["item_id"] == "0"  # 2x too big scores worst
    assert "Why rows were lost" in to_markdown(report)


def test_inspector_strict_run_explains_missing_unit(tmp_path):
    run = _write_run(tmp_path, [
        {"item_id": "0", "raw_response": "3.12", "parsed_value": None, "status": "invalid answer; leave prediction blank"},
    ])
    run_strict = run.rename(tmp_path / "base_strict_bf16")
    report = inspect_run(run_strict)
    assert report["require_unit"] is True
    reason = [r for r in report["invalid"] if r["item_id"] == "0"][0]["reason"]
    assert "Unit is missing" in reason


# ---------------------------------------------------------------- distillation set
def test_video_family():
    assert video_family("captured_0013x") == "captured_0013"
    assert video_family(" captured_0041x") == "captured_0041"
    assert video_family("simulation_0034_segmented") == "simulation_0034"
    assert video_family("internet_0001") == "internet_0001"
    assert format_answer(1.234567891, "m") == "1.23457 m"


QUESTIONS = [
    {"video_id": "simulation_0007", "question": "Width of the pier in meters?", "fps": 24, "prior": "boat = 3.62m",
     "inference_type": "SS", "video_type": "S2MC"},
    {"video_id": "captured_0013s", "question": "Length of the block in cm?", "fps": 30, "prior": "ruler = 1 cm",
     "inference_type": "SS", "video_type": "S2MC"},
    {"video_id": "captured_0013", "question": "Speed of the cart in cm/s?", "fps": 30, "prior": "ruler = 1 cm",
     "inference_type": "DS", "video_type": "D2MC"},
    {"video_id": "internet_0050", "question": "Height of the man in meters?", "fps": 25, "prior": "car = 4m",
     "inference_type": "SS", "video_type": "S2MC"},
    {"video_id": "internet_0051", "question": "Speed of the car in m/s?", "fps": 25, "prior": "car = 4m",
     "inference_type": "DS", "video_type": "D2MC"},
]
TEACHER = [
    {"id": "1", "video_id": "simulation_0007", "parsed_value": 1.48},
    {"id": "2", "video_id": "captured_0013s", "parsed_value": 12.0},
    {"id": "3", "video_id": "captured_0013", "parsed_value": 3.0},
    {"id": "4", "video_id": "internet_0050", "parsed_value": 0},      # zero: dropped
    {"id": "5", "video_id": "internet_0051", "parsed_value": -3.0},   # negative speed: fails contract
]


def test_family_exclusion_is_stricter_than_video_exclusion():
    rows, report = build_rows(QUESTIONS, TEACHER, {"captured_0013"}, "/videos")
    assert [r["video_id"] for r in rows] == ["simulation_0007"]
    assert report["dropped_validation_family"] == 2
    assert report["dropped_teacher_zero_or_nonfinite"] == 1
    assert report["dropped_teacher_fails_contract"] == 1
    assert report["kept_validation_families"] == 0
    assert rows[0]["answer"] == "1.48 m" and rows[0]["prior"] == "boat = 3.62m"
    assert rows[0]["video_path"].endswith("simulation_0007.mp4") and rows[0]["category"] == "S2"

    rows, report = build_rows(QUESTIONS, TEACHER, {"captured_0013"}, "/videos", exclude="video")
    assert sorted(r["video_id"] for r in rows) == ["captured_0013s", "simulation_0007"]
    assert report["kept_validation_families"] == 1  # the variant leaks: why "family" is the default


def test_id_join_is_checked():
    wrong = [dict(TEACHER[0], video_id="simulation_9999")] + TEACHER[1:]
    with pytest.raises(ValueError, match="id join is wrong"):
        build_rows(QUESTIONS, wrong, set(), "/videos")


def test_distill_rows_pass_the_training_contract():
    from physics_through_ai_eyes.training import validate_training_row
    rows, _ = build_rows(QUESTIONS, TEACHER, set(), "/videos", exclude="none")
    assert len(rows) == 3
    for row in rows:
        validate_training_row(row)


# ---------------------------------------------------------------- training helpers
def test_planned_steps():
    assert planned_optimizer_steps(2991, 8, 1) == 374
    assert planned_optimizer_steps(2991, 8, 1, max_steps=20) == 20
    assert planned_optimizer_steps(16, 8, 2) == 4
    with pytest.raises(ValueError):
        planned_optimizer_steps(0, 8, 1)


def test_loss_summary():
    s = loss_summary([2.0, 1.8, 1.0, 0.9, 0.5, 0.4], window=2)
    assert s["all_finite"] and s["first_mean"] == 1.9 and abs(s["last_mean"] - 0.45) < 1e-12 and s["change"] < 0
    assert loss_summary([1.0, float("nan")])["all_finite"] is False
    assert loss_summary([])["steps"] == 0
