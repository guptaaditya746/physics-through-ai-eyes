"""The saved numbers must come from this code, and the pages must show the saved numbers."""
import json
import os
import pathlib
import subprocess
import sys

import demo
import pytest
from make_results import RUN, distillation_facts, score_rows_of, settings_table
from paired_compare import load, paired

ROOT = pathlib.Path(__file__).resolve().parents[1]
SAVED = {name: json.loads((ROOT / "results" / f"{name}.json").read_text())
         for name in ("scores", "paired_intervals", "distillation")}
ROWS = {"Distilled": "distilled LoRA", "48 instead": "48 vs 16", "524k instead": "524k vs 262k",
        "Context shown": "context vs question only, average"}


def test_saved_scores_come_from_the_run():
    assert SAVED["scores"] == settings_table()
    assert SAVED["distillation"] == distillation_facts()


def test_saved_question_interval_is_the_published_one():
    row = next(r for r in SAVED["paired_intervals"]["comparisons"] if r["comparison"].startswith("distilled"))
    first, second = (load(RUN / "physics" / row[k] / "score.json") for k in "ab")
    difference, low, high, p = paired(first, second, 4000)
    assert row["difference"] == pytest.approx(difference, abs=1e-5)
    assert row["by_question"] == {"interval": [round(low, 5), round(high, 5)], "p": p}


def test_results_hold_no_rows():
    """Averages only: nothing with 158 entries, and no video names."""
    text = "".join(json.dumps(v) for v in SAVED.values())
    assert "video_id" not in text and "simulation_" not in text and "captured_" not in text and "internet_" not in text
    assert len(score_rows_of(RUN / "physics" / "sweep_ctx_f16_p262144" / "score.json")[0]) == 158


def _shown(values):
    return "[" + ", ".join(f"{v:+.3f}".replace("-", "−") for v in values) + "]"


@pytest.mark.parametrize("page", ["README.md", "NOTES.md"])
@pytest.mark.parametrize("start", ROWS)
def test_table_matches_saved_intervals(page, start):
    row = next(r for r in SAVED["paired_intervals"]["comparisons"] if r["comparison"].startswith(ROWS[start]))
    line = next(x for x in (ROOT / page).read_text().splitlines() if x.startswith(f"| {start}"))
    assert f"{row['difference']:+.3f}" in line
    for key in ("by_question", "by_video", "by_video_strict"):
        assert _shown(row[key]["interval"]) in line


def test_pages_show_the_saved_scores():
    readme = (ROOT / "README.md").read_text()
    sweeps = {n: v for n, v in SAVED["scores"].items() if n.startswith("sweep")}
    for kind in ("_ctx_", "_q_"):
        values = [v["mra"] for n, v in sweeps.items() if kind in n]
        assert f"{min(values):.3f}–{max(values):.3f}" in readme
    small = [-v["typical_error_percent"][c] for v in sweeps.values() for c in ("S2", "S3")]
    assert f"{min(small):.0f}% to {max(small):.0f}% too small" in readme


def test_demo_measures_the_known_scene():
    scene, frames = demo.one_scene()
    saved = json.loads((ROOT / "results" / "demo" / "demo.json").read_text())["one_scene"]
    assert len(frames) == 30
    for name, row in scene["rows"].items():
        assert row["measured"] == pytest.approx(row["truth"], rel=0.02)
        assert row["measured"] == pytest.approx(saved["rows"][name]["measured"])
        assert f"| {row['measured']:.3f} " in (ROOT / "README.md").read_text()


def test_demo_wrong_ruler_and_two_frames():
    short, _ = demo.one_scene(scale_error=-0.2)
    right, _ = demo.one_scene()
    for name in short["rows"]:
        assert short["rows"][name]["measured"] == pytest.approx(0.8 * right["rows"][name]["measured"])
    two, _ = demo.one_scene(frame_count=2)
    assert two["rows"]["acceleration"] == {"truth": 0.4, "measured": None, "mra": 0.0}


@pytest.mark.parametrize("pipeline", ["__default__", "tracking", "evaluation"])
def test_kedro_runs_from_a_fresh_clone_without_editing_files(pipeline):
    """conf/local was missing, so every kedro command failed."""
    before = (ROOT / "pyproject.toml").read_bytes()
    env = {k: v for k, v in os.environ.items() if k not in ("DO_NOT_TRACK", "KEDRO_DISABLE_TELEMETRY")}
    env["PYTHONPATH"] = str(ROOT / "src")
    done = subprocess.run([sys.executable, "-m", "kedro", "run", f"--pipeline={pipeline}"], cwd=ROOT, env=env,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (ROOT / "pyproject.toml").read_bytes() == before


def test_run3_numbers_on_the_pages_match_the_file():
    run3 = json.loads((ROOT / "results" / "run3_20261228.json").read_text())
    audit, order = run3["leak_audit"], run3["frame_order"]
    assert audit["questions"] == 600 and not audit["mostly_leakage"]
    change = audit["distilled_minus_base"]
    gain = f"{change['difference']:+.3f} [{change['interval'][0]:+.3f}, {change['interval'][1]:+.3f}]"
    shuffled = f"{order['shuffled_minus_ordered']['difference']:+.3f}"
    for page in ("README.md", "NOTES.md", "STUDY_CONCLUSION.md"):
        text = (ROOT / page).read_text(encoding="utf-8")
        assert gain in text.replace("** | [", " ["), page
        assert shuffled in text, page
    assert f"{audit['base']:.3f} | {audit['distilled']:.3f}" in (ROOT / "NOTES.md").read_text(encoding="utf-8")
    assert not order["rule_result"]["rule_met"]


def test_copying_check_on_known_answers_and_pages():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from shortcut_summary import given_number, is_copy

    row = {"ground_truth_prior": "diameter of the red ball = 0.5 m", "question": "What is the height of the box in cm?"}
    assert is_copy(50.0, given_number(row)) and is_copy(0.5, given_number(row)) and not is_copy(40.0, given_number(row))
    saved = json.loads((ROOT / "results" / "shortcut_20261228.json").read_text())
    base, distilled = saved["models"]["base"], saved["models"]["distilled"]
    for page in ("README.md", "NOTES.md"):
        text = (ROOT / page).read_text(encoding="utf-8")
        assert f"{100 * base['copied']:.0f}% of its answers" in text
        assert f"only {100 * saved['given_number_is_the_answer']:.0f}% of the questions" in text
        assert f"{distilled['rank_correlation']['speed']:.2f}" in text


def test_median_of_five_on_the_pages():
    five = json.loads((ROOT / "results" / "run3_20261228.json").read_text())["median_of_five"]
    change = five["five_minus_normal"]
    text = f"{change['difference']:+.3f} [{change['interval'][0]:+.3f}, {change['interval'][1]:+.3f}]"
    for page in ("README.md", "NOTES.md", "STUDY_CONCLUSION.md"):
        assert text in (ROOT / page).read_text(encoding="utf-8"), page
    followups = json.loads((ROOT / "results" / "run3_followups_20261228.json").read_text())
    assert not any(r["rule_met"] for r in followups.values() if isinstance(r, dict))


def test_changed_number_test_on_the_pages():
    saved = json.loads((ROOT / "results" / "number_test_20261228.json").read_text())
    base, distilled = saved["models"]["base"], saved["models"]["distilled"]
    assert saved["base_copies_confirmed"] and saved["distilled_copies_less_confirmed"]
    same = [f"{100 * m['answers']['stays_the_same'] / saved['used_scenes']:.0f}%" for m in (base, distilled)]
    for page in ("README.md", "NOTES.md"):
        text = (ROOT / page).read_text(encoding="utf-8")
        assert f"{100 * base['copy']['mean']:.0f}%" in text and all(s in text for s in same), page
    notes = (ROOT / "NOTES.md").read_text(encoding="utf-8")
    for m in (base, distilled):
        assert f"from {m['mra']['real']:.3f} to {m['mra']['scaled']:.3f}" in notes
        low, high = (100 * v for v in m["copy"]["interval"])
        assert f"{100 * m['copy']['mean']:.0f}% [{low:.0f}, {high:.0f}]" in notes


def test_clean_model_on_the_pages():
    saved = json.loads((ROOT / "results" / "clean_20261228.json").read_text())
    assert saved["rule_met"] is False
    for test in ("simulated_scenes", "benchmark_videos_32_frames", "benchmark_videos_16_frames"):
        gain = saved[test]["clean_minus_base"]
        low, high = gain["interval"]
        text = f"{gain['difference']:+.3f} [{low:+.3f}, {high:+.3f}]".replace("-", "−")
        assert text in (ROOT / "NOTES.md").read_text(encoding="utf-8")
        if "16" not in test:
            assert text in (ROOT / "README.md").read_text(encoding="utf-8")
            assert text in (ROOT / "STUDY_CONCLUSION.md").read_text(encoding="utf-8")


def test_dashboard_gets_only_numbers():
    import log_wandb

    saved = json.loads((ROOT / "results" / "clean_20261228.json").read_text())
    assert set(log_wandb.scores(saved)) == {"base", "distilled", "clean"}
    assert log_wandb.curve("  step   10/322  loss 1.0000  grad   3.500  lr 2.0e-06   23.8s/step") == [(10, 1.0, 3.5, 2e-06)]
