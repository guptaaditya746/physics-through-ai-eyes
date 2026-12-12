"""Run-3 physics pieces: synthetic scenes, sampled-answer handling, calibration."""
import csv
import json
import math
import random

import pytest

from physics_through_ai_eyes import run3_analysis as ra
from physics_through_ai_eyes import synth_scenes as ss
from physics_through_ai_eyes.answer_contract import parse_answer, quantity_allows_negative, requested_unit
from physics_through_ai_eyes.model_inference import _trim_generation, median


def test_scene_is_deterministic_and_seeds_differ():
    assert ss.make_scene(5) == ss.make_scene(5)
    assert ss.make_scene(5) != ss.make_scene(6)


@pytest.mark.parametrize("seed", range(200))
def test_questions_parse_and_answers_are_positive(seed):
    scene = ss.make_scene(seed)
    inference_type, question, prior, depth_info, answer = ss.make_question(scene, random.Random(seed))
    unit = requested_unit(question)
    assert answer > 0 and math.isfinite(answer)
    parse_answer(f"{answer} {unit}", unit, allow_negative=quantity_allows_negative(question))
    assert inference_type in {"SS", "SD", "DS", "DD"}
    assert bool(depth_info) == scene["three_d"]
    assert "=" in prior


@pytest.mark.parametrize("seed", range(60))
def test_objects_stay_in_frame(seed):
    scene = ss.make_scene(seed)
    for obj in scene["objects"]:
        for t in (0.0, ss.SECONDS / 2, ss.SECONDS - 1 / ss.FPS):
            x, y, z = ss.position(obj, t)
            u, _ = ss._project([x, y, z])
            _, foot = ss._project([x, -scene["camera_height"], z])
            assert -0.05 * ss.WIDTH <= u <= 1.05 * ss.WIDTH
            assert foot <= ss.HEIGHT


def test_pinhole_size_ratio_recovers_size_in_2d_scenes():
    """In a 2D scene every object is at the same depth, so pixel ratios give exact sizes."""
    checked = 0
    for seed in range(400):
        scene = ss.make_scene(seed)
        if scene["three_d"]:
            continue
        a, b = scene["objects"][0], scene["objects"][2]
        za, zb = a["p0"][2], b["p0"][2]
        assert za == pytest.approx(zb)
        pixels_a, pixels_b = ss.FOCAL * a["w"] / za, ss.FOCAL * b["w"] / zb
        assert pixels_a / pixels_b * b["w"] == pytest.approx(a["w"], rel=1e-9)
        checked += 1
    assert checked > 100


def test_build_writes_disjoint_splits(tmp_path):
    pytest.importorskip("imageio")
    manifest = ss.build(tmp_path, n_train=6, n_test=3, workers=1)
    assert manifest["n_train"] == 6
    train = json.loads((tmp_path / "train.json").read_text())
    with (tmp_path / "questions_test.csv").open(encoding="utf-8-sig") as handle:
        test = list(csv.DictReader(handle))
    assert {r["video_id"] for r in train}.isdisjoint({r["video_id"] for r in test})
    for row in train:
        parse_answer(row["answer"], requested_unit(row["question"]),
                     allow_negative=quantity_allows_negative(row["question"]))
        assert (tmp_path / "videos" / f"{row['video_id']}.mp4").stat().st_size > 1000


def test_trim_generation_cuts_at_first_eos_and_ignores_padding():
    assert _trim_generation([5, 6, 9, 9, 9], {9}, pad_id=None) == {"new_tokens": 3, "ended_with_eos": True}
    assert _trim_generation([5, 6, 0, 0], {9}, pad_id=0) == {"new_tokens": 2, "ended_with_eos": False}
    assert _trim_generation([5, 6, 7], {9}) == {"new_tokens": 3, "ended_with_eos": False}


def test_median():
    assert median([3, 1, 2]) == 2
    assert median([4, 1, 2, 3]) == 2.5


def _fake_run(tmp_path, bias, noise=0.15, seed=0):
    rng = random.Random(seed)
    labels = tmp_path / "labels.csv"
    journal = tmp_path / "journal.jsonl"
    columns = ["", "video_id", "video_type", "inference_type", "ground_truth_posterior"]
    rows = []
    for i in range(240):
        category = ["S2", "D2", "S3", "D3"][i % 4]
        rows.append({"": str(i), "video_id": f"clip_{i // 4:03d}", "video_type": "V" + category[1] + "MC",
                     "inference_type": category[0] + "S", "ground_truth_posterior": f"{rng.uniform(1, 50):.3f}"})
    with labels.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    with journal.open("w", encoding="utf-8") as handle:
        for row in rows:
            truth = float(row["ground_truth_posterior"])
            samples = [truth * bias * math.exp(rng.gauss(0, noise)) for _ in range(5)]
            handle.write(json.dumps({"item_id": row[""], "parsed_value": samples[0],
                                     "sample_values": samples}) + "\n")
    return journal, labels


def test_calibration_corrects_a_systematic_underestimate(tmp_path):
    journal, labels = _fake_run(tmp_path, bias=0.65)
    report = ra.calibrate(journal, labels)
    glob = report["variants"]["global"]
    assert glob["vs_identity"]["ci95"][0] > 0.05
    assert 1.3 < report["global_factor_all_rows"] < 1.75


def test_calibration_does_no_harm_without_bias(tmp_path):
    journal, labels = _fake_run(tmp_path, bias=1.0)
    report = ra.calibrate(journal, labels)
    assert abs(report["variants"]["global"]["vs_identity"]["delta"]) < 0.02


def test_sample_aggregation_median_beats_single_noisy_sample(tmp_path):
    journal, labels = _fake_run(tmp_path, bias=1.0, noise=0.4)
    report = ra.samples(journal, labels)
    assert report["mra"]["median"] > report["mra"]["first"]
    assert report["median_vs_first"]["delta"] > 0
