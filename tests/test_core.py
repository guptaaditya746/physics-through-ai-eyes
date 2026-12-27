"""Pure-Python checks of the parser, the metric, the prompt ending and the tracking formulas."""
import pytest

from physics_through_ai_eyes.answer_contract import parse_answer, requested_unit
from physics_through_ai_eyes.mra import row_mra, score_rows
from physics_through_ai_eyes.prompting import close_thinking
from physics_through_ai_eyes.tracking import acceleration_from_track, speed_from_track


def test_unit_and_answer():
    assert requested_unit("What is the speed in m/s?") == "m/s"
    assert parse_answer("2.5 m/s", "m/s")["value"] == 2.5
    with pytest.raises(ValueError):
        parse_answer("2.5 cm/s", "m/s")


def test_row_mra():
    assert row_mra(10, 10) == 1.0
    assert row_mra(100, 10) == 0.0


def test_invalid_predictions_count_as_zero():
    rows = [
        {"parsed_value": "10", "ground_truth_posterior": "10", "category": "S2"},
        {"parsed_value": "", "ground_truth_posterior": "10", "category": "S2"},
    ]
    assert score_rows(rows)["mra_by_category"]["S2"] == 0.5


def test_close_thinking():
    done = "x<think>\n\n</think>\n\n"
    assert close_thinking(done) == done
    assert close_thinking("x<think>\n") == done
    assert close_thinking("x") == done


def test_speed():
    result = speed_from_track([[0, 0], [10, 0], [20, 0]], [0, 1, 2], 1.0, 100.0)
    assert abs(result["value"] - 0.1) < 1e-9


@pytest.mark.parametrize("times", [[0, 1, 2], [0, 0.1, 0.2, 0.3, 0.4], [0, 0.5, 2.0, 2.2]])
def test_constant_acceleration_is_recovered(times):
    """x = 3t + 2t^2 has acceleration 4. The old formula gave 2 for three frames."""
    track = [[3 * t + 2 * t * t, 0] for t in times]
    assert acceleration_from_track(track, times, 1.0, 1.0)["value"] == pytest.approx(4)


def test_bare_number_only_when_allowed():
    with pytest.raises(ValueError):
        parse_answer("3.12", "m")
    assert parse_answer("3.12", "m", require_unit=False)["value"] == 3.12
    with pytest.raises(ValueError):
        parse_answer("3.12 cm", "m", require_unit=False)  # a wrong unit is still rejected
