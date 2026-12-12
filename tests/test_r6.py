"""R6: mechanism tests, the CPU dry-run fakes and the run-3 comparison/figure plumbing."""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from physics_through_ai_eyes import dry_run
from physics_through_ai_eyes.r6 import conformal_coverage, derivative_order, study
from physics_through_ai_eyes.video_input import reorder_frames

CLUSTER = Path(__file__).parents[1] / "cluster"


def _module(name):
    spec = importlib.util.spec_from_file_location(f"cluster_{name}", CLUSTER / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(CLUSTER))
    spec.loader.exec_module(module)
    return module


runner = _module("refinement")


def test_derivative_order():
    assert derivative_order("What is the acceleration of the ball in m/s^2?") == 2
    assert derivative_order("What is the speed of the car in km/h?") == 1
    assert derivative_order("What is the velocity of the box?") == 1
    assert derivative_order("What is the height of the woman in meters?") == 0


def test_conformal_coverage_rank_rule():
    residual = np.r_[np.arange(1, 10, dtype=float), np.inf]  # 9 finite + one invalid row
    calib = np.r_[np.ones(9, bool), False]
    # n = 9, alpha 0.2: rank ceil(10 * 0.8) = 8 -> q = 8; rows 1..8 covered, 9 not, inf never
    assert conformal_coverage(residual, calib, np.ones(10, bool)) == pytest.approx(0.8)
    assert conformal_coverage(residual, np.r_[np.ones(2, bool), np.zeros(8, bool)], np.ones(10, bool)) == 0.9


def test_reorder_frames():
    frames = np.arange(16)[:, None]
    assert reorder_frames(frames).tolist() == frames.tolist()
    assert reorder_frames(frames, "reverse")[0, 0] == 15
    shuffled = reorder_frames(frames, "shuffle")
    assert sorted(shuffled[:, 0]) == list(range(16)) and shuffled[:, 0].tolist() != list(range(16))
    assert reorder_frames(frames, "shuffle").tolist() == shuffled.tolist()  # fixed seed
    with pytest.raises(ValueError):
        reorder_frames(frames, "sideways")


def _fixture(tmp_path, shuffled_scale=1.0):
    labels = tmp_path / "labels.csv"
    questions = ["What is the length of the box in m?", "What is the speed of the ball in m/s?",
                 "What is the acceleration of the cart in m/s^2?"]
    with labels.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["", "video_id", "question", "ground_truth_posterior", "video_type", "inference_type"])
        for i in range(158):
            w.writerow([i, f"simulation_{i % 20:04d}", questions[i % 3], 2.0, "D3" if i % 2 else "D2", "Static"])
    rng = np.random.default_rng(0)
    for run, scale in (("sweep_ctx_f16_p262144", 1.0), ("shuffle_ctx_f16_p262144", shuffled_scale)):
        folder = tmp_path / "physics" / run
        folder.mkdir(parents=True)
        rows = []
        for i in range(158):
            noisy = 2.0 * np.exp(rng.normal(0, 0.05 if i % 3 == 0 else 0.4)) * (scale if i % 3 else 1.0)
            rows.append(json.dumps({"item_id": i, "parsed_value": None if i == 5 else float(noisy)}))
        (folder / "predictions.journal.jsonl").write_text("\n".join(rows))
    return labels


@pytest.mark.parametrize("kind", ["shuffle", "derivative", "conformal"])
def test_studies_run_and_report(tmp_path, kind):
    labels = _fixture(tmp_path, shuffled_scale=3.0)
    spec = study(kind, tmp_path, labels, tmp_path)
    result = runner.evaluate(dict(spec, slots=10))
    json.dumps(result, allow_nan=False)
    assert result["status"] in ("supported", "failed", "inconclusive")
    assert result["level"] == 99.5
    if kind in ("shuffle", "derivative"):
        # planted: speed/acceleration rows are noisier and only they are hurt by shuffling
        assert result["status"] == "supported", result
        assert spec["panel"]["labels"][0].startswith("order 0")


def test_study_rejects_incomplete_journal(tmp_path):
    labels = _fixture(tmp_path)
    journal = tmp_path / "physics" / "sweep_ctx_f16_p262144" / "predictions.journal.jsonl"
    journal.write_text("\n".join(journal.read_text().splitlines()[:-1]))
    with pytest.raises(ValueError):
        study("derivative", tmp_path, labels, tmp_path)


def test_r6_figure_and_collect(tmp_path):
    labels = _fixture(tmp_path, shuffled_scale=3.0)
    result = runner.evaluate(dict(study("shuffle", tmp_path, labels, tmp_path), slots=10))
    runner.draw("physics_shuffle", json.loads(json.dumps(result)), tmp_path / "plots")
    assert (tmp_path / "plots" / "physics_shuffle.png").stat().st_size > 10_000
    (tmp_path / "refinement").mkdir()
    (tmp_path / "refinement" / "physics_shuffle.json").write_text(json.dumps(result))
    (tmp_path / "status.tsv").write_text("physics_shuffle\t0\t1\nphysics_conformal\t1\t1\n")
    runner.collect(tmp_path)
    text = (tmp_path / "SUMMARY.md").read_text()
    assert "Does temporal order carry the dynamics?" in text and "## physics_conformal" in text


# ---------------------------------------------------------------- dry-run fakes
def test_fake_answer_is_marked_and_seeded():
    a = dry_run.fake_answer(2.0, "m", ("cfg", 1))
    assert a == dry_run.fake_answer(2.0, "m", ("cfg", 1))
    assert dry_run.fake_answer(None, "m", ("cfg", 1)).startswith("FAKE")
    value, unit = a.split()
    assert unit == "m" and 0.1 < float(value) < 40


def test_fake_training_schema(tmp_path):
    result = dry_run.fake_training(tmp_path / "adapter", max_steps=20)
    saved = json.loads((tmp_path / "adapter" / "training_history.json").read_text())
    assert saved["result"]["fake"] and len(saved["history"]) == 20
    assert {"all_finite", "first_mean", "last_mean"} <= set(result["loss"])
    assert (tmp_path / "adapter" / "adapter_model.safetensors").read_bytes().startswith(b"FAKE")


def test_fake_inference_end_to_end(tmp_path, monkeypatch):
    pytest.importorskip("decord")
    pytest.importorskip("imageio")
    csv_path = tmp_path / "q.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["", "video_id", "fps", "inference_type", "video_type", "question", "ground_truth_prior",
                    "depth_info", "ground_truth_posterior"])
        w.writerow([0, " clip_a", 10, "SS", "S2", "What is the length of the box in m?", "", "", 2.0])
        w.writerow([1, "clip_b", 10, "DS", "D3", "What is the speed of the ball in m/s?", "", "", 3.0])
    assert dry_run.tiny_videos(csv_path, tmp_path / "videos") == 2
    from physics_through_ai_eyes import inference_cli

    monkeypatch.setenv("QUANTIPHY_FAKE_VLM", "1")
    inference_cli.main(["--questions-csv", str(csv_path), "--video-dir", str(tmp_path / "videos"),
                        "--output-csv", str(tmp_path / "out" / "predictions.csv"), "--validation-data",
                        "--accept-bare-number", "--frames", "4", "--samples", "3"])
    rows = [json.loads(x) for x in (tmp_path / "out" / "predictions.journal.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and all(len(r["sample_values"]) == 3 for r in rows)
    assert all(r["status"] in ("accepted", "invalid answer; leave prediction blank") for r in rows)


def test_fake_measurement_db(tmp_path):
    import pyarrow.parquet as pq

    assert dry_run.fake_measurement_db(tmp_path, benchmarks=2, subjects=5, items=70) == 2
    table = pq.read_table(tmp_path / "fake_bench_00" / "formatted_tables" / "responses.parquet")
    assert table.column_names == ["subject_id", "item_id", "correct"] and table.num_rows == 350


# ---------------------------------------------------------------- run-3 comparisons and figure
def _score(path, values):
    path.mkdir(parents=True)
    rows = [{"row_index": i, "category": "S2D2S3D3"[2 * (i % 4):2 * (i % 4) + 2], "mra": v} for i, v in enumerate(values)]
    (path / "score.json").write_text(json.dumps({"rows": rows, "mra_average": float(np.mean(values)),
                                                 "mra_by_category": {}, "invalid_count": 0}))


def test_paired_compare_uses_previous_run(tmp_path):
    compare = _module("paired_compare")
    run, prev = tmp_path / "run", tmp_path / "prev"
    _score(run / "physics" / "clean_ctx_f32_p262144", [0.9] * 40)
    _score(prev / "physics" / "sweep_ctx_f32_p262144", [0.5] * 40)
    _score(run / "physics" / "synthtest_base", [0.5] * 40)
    _score(run / "physics" / "synthtest_distill", [0.51] * 40)
    found = {label for *_, label, _, _ in [(a, b, label, fa, fb) for a, b, label, fa, fb in compare.available(run, prev)]}
    assert "P7 clean LoRA vs base, validation" in found
    assert not compare.available(run, None) or "P7 clean LoRA vs base, validation" not in {
        x[2] for x in compare.available(run, None)}
    compare.main([str(run), "--previous", str(prev), "--out", str(tmp_path / "p.md"), "--reps", "200"])
    text = (tmp_path / "p.md").read_text()
    assert "P7 clean adapter: COUNTS" in text and "P5 leak audit" in text and "mostly leakage" in text


def test_run3_headline_figure(tmp_path):
    plots = _module("plot_results")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = {"run": "x", "dry_run": True,
            "physics": [{"name": "clean_ctx_f32_p262144", "intervals": {"Average": [0.5, 0.4, 0.6]}},
                        {"name": "synthtest_base", "intervals": {"Average": [0.4, 0.3, 0.5]}}],
            "mask": {"n_test": 300, "arms": {"honest_system": [0.02, -0.01, 0.05, 0.0]}},
            "replay": {"benchmarks": 12, "methods": {"beta_binomial_m2": [-0.01, -0.02, 0.0]}},
            "length_probe": {"headline": 0.55, "controls": {"problem characters": 0.5}}}
    plots.fig_run3(plt, data, tmp_path)
    assert (tmp_path / "run3_headlines.png").stat().st_size > 10_000
