import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from physics_through_ai_eyes.r5 import anchored, decode, study

spec = importlib.util.spec_from_file_location(
    "cluster_r5", Path(__file__).parents[1] / "cluster/refinement.py"
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_utility():
    assert decode([None, 0, float("nan")], True) is None
    assert decode([1, 1, 1, 2, 100], True) == 1


def test_no_self_anchor():
    group = {"x": {"truth": 100}, "y": {"truth": 6}}
    base = {"x": {"parsed_value": 2}, "y": {"parsed_value": 3}}
    assert anchored("x", group, base) == 4
    assert anchored("x", {"x": group["x"]}, base) == 2


@pytest.mark.parametrize("kind", ["context", "anchor", "scaling", "utility"])
def test_journal(tmp_path, kind):
    path = tmp_path / "labels.csv"
    with path.open("w") as f:
        w = csv.writer(f)
        w.writerow(
            ["", "video_id", "ground_truth_posterior", "video_type", "inference_type"]
        )
        for i in range(158):
            w.writerow(
                [i, f"simulation_{i % 20:04d}", 2, "D3" if i % 2 else "D2", "Static"]
            )
    for run in (
        "sweep_q_f16_p262144",
        "sweep_ctx_f16_p262144",
        "samples5_ctx_f16_p262144",
    ):
        folder = tmp_path / "physics" / run
        folder.mkdir(parents=True)
        (folder / "predictions.journal.jsonl").write_text(
            "\n".join(
                json.dumps(
                    {
                        "item_id": i,
                        "parsed_value": 1,
                        "sample_values": [1, 1, 2, 2, None],
                    }
                )
                for i in range(158)
            )
        )
    result = runner.evaluate(dict(study(kind, tmp_path, path, tmp_path), slots=7))
    assert result["n"] == 20 and result["draws"] >= 5940
    runner.draw("physics_" + kind, result, tmp_path)


def test_strata_and_guard():
    rows = np.array([[1, np.nan], [np.nan, 2]] * 15)
    assert (
        runner.evaluate({"pairs": rows, "stratified": True, "direction": 1})["delta"]
        == 1
    )
    assert (
        runner.evaluate(
            {
                "pairs": np.array([[2, 1]] * 20),
                "empirical": np.zeros(20),
                "direction": -1,
            }
        )["status"]
        == "failed"
    )


def test_pending():
    assert runner.evaluate({"n": 0, "unit": "labels"})["status"] == "inconclusive"
