"""Intervals for paired differences when questions share a video."""
import numpy as np
import pytest

from physics_through_ai_eyes.intervals import bootstrap_interval, few_groups_interval, mean_difference


def test_categories_count_equally():
    # category a: mean 1 from three questions, category b: mean 0 from one question
    assert mean_difference([1, 1, 1, 0], ["a", "a", "a", "b"]) == 0.5


def test_copies_of_a_question_do_not_add_certainty_when_videos_are_drawn():
    """Ten identical questions per video carry the information of one."""
    single = np.random.default_rng(0).normal(0.1, 1, 24)
    category = np.arange(24) % 4
    copied, copied_category, video = np.repeat(single, 10), np.repeat(category, 10), np.repeat(np.arange(24), 10)
    alone = bootstrap_interval(single, category)
    by_video = bootstrap_interval(copied, copied_category, video)
    by_question = bootstrap_interval(copied, copied_category)
    assert by_video == pytest.approx(alone)
    assert by_question[1] - by_question[0] < 0.5 * (by_video[1] - by_video[0])


def test_a_video_is_kept_whole():
    """Two videos in one category, all +1 or all -1: a resample gives only -1, 0 or +1."""
    low, high, p = bootstrap_interval([1] * 5 + [-1] * 5, ["a"] * 10, ["v"] * 5 + ["w"] * 5)
    assert (low, high) == (-1, 1) and p == 1.0


def test_strict_interval_by_hand():
    # one category, 6 videos with one question each: the textbook t interval with 5 degrees of freedom
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    half = 2.571 * np.std(values, ddof=1) / 6 ** 0.5
    assert few_groups_interval(values, ["a"] * 6, range(6)) == pytest.approx((3.5 - half, 3.5 + half), abs=0.01)


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        bootstrap_interval([1, 2], ["a"])
    with pytest.raises(ValueError):
        few_groups_interval([1, 2], ["a", "a"], ["v", "v"])
