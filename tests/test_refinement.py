import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from physics_through_ai_eyes.refinement import slope, study, track

spec = importlib.util.spec_from_file_location(
    "cluster_refinement", Path(__file__).parents[1] / "cluster/refinement.py"
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_camera():
    np.testing.assert_allclose(track(np.array([1.0, -1]), np.array([3, 6])), [60, -30])


def test_outlier():
    t = np.arange(13)
    x = t * 3
    x[-1] = -100
    assert slope(t, x, True) == 3 and slope(t, x) < 3


@pytest.mark.parametrize("kind", ["depth", "robust", "bounce"])
def test_synthetic_mechanisms(kind):
    r = runner.evaluate(study(kind))
    assert r["n"] == 240 and r["ci"][0] > 0


def test_paired_null_and_missing():
    a = {"direction": 1, "pairs": np.ones((20, 2))}
    assert runner.evaluate(a.copy())["status"] == "failed"
    a["edges"] = np.array([[0, 1]] * 20).T
    assert runner.evaluate(a)["status"] == "inconclusive"


def test_rebuild(tmp_path, monkeypatch):
    stage = "physics_depth"
    (tmp_path / "status.tsv").write_text(stage + "\t0\t1\nmath_turn\t1\t1\n")
    folder = tmp_path / "refinement"
    folder.mkdir()
    (folder / (stage + ".json")).write_text(json.dumps(runner.evaluate(study("depth"))))
    runner.collect(tmp_path)
    summary = tmp_path / "SUMMARY.md"
    assert "Stage failed" in summary.read_text()
    monkeypatch.setattr("sys.argv", ["test", "redraw", str(summary)])
    runner.main()
    assert (tmp_path / "plots" / (stage + ".pdf")).stat().st_size > 1000
