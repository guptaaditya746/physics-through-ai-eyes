import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import number_test as nt  # noqa: E402


def rows(n=100):
    real = [{"": f"new-{i}", "question": "What is the average speed of the white box in cm/s?", "depth_info": "t=0.5s, distance_box_camera = 2.0000 m",
             "ground_truth_prior": f"speed of the red ball = {5 + i / 10:.2f} cm/s", "ground_truth_posterior": str(2 * (5 + i / 10))} for i in range(n)]
    return real, [nt.scaled(r) for r in real]


def test_scaling_changes_lengths_and_not_times():
    new = nt.scaled(rows(1)[0][0])
    assert new["ground_truth_prior"] == "speed of the red ball = 8.5 cm/s"
    assert new["depth_info"] == "t=0.5s, distance_box_camera = 3.4000 m"
    assert float(new["ground_truth_posterior"]) == 17.0


def test_rule_tells_copying_from_measuring():
    real, big = rows()
    measure = {v: {r[""]: float(r["ground_truth_posterior"]) for r in t} for v, t in (("real", real), ("scaled", big))}
    copy = {v: {r[""]: nt.given_number(r)[0] for r in t} for v, t in (("real", real), ("scaled", big))}
    found = nt.score(real, big, {"base": copy, "distilled": measure})
    assert found["base_copies_confirmed"] and found["distilled_copies_less_confirmed"]
    assert found["models"]["distilled"]["answers"]["grows_without_copying"] == 100
    assert not nt.score(real, big, {"base": measure, "distilled": measure})["base_copies_confirmed"]
