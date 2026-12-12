#!/usr/bin/env bash
# CPU DRY RUN of cluster/run_all.sh: every stage, in the real order, with tiny settings.
# NOTHING it produces is a result. It exists to find integration bugs (paths, file names,
# schemas, chained stages, summary and figure crashes) before GPU hours are spent.
#
#   DRY_VENV=/path/to/venv bash cluster/dry_run.sh            # all stages
#   DRY_VENV=... ONLY=physics_samples,physics_scaling bash cluster/dry_run.sh   # a subset, same OUT
#
# What is real and what is fake:
#   real   the driver, every stage function, every analysis/summary/figure script, the MuJoCo and
#          NumPy renderers, the pinned AIMO parquet, MATH problems and MASK/ARC rows (downloaded at
#          run time from Hugging Face), the MASK harness and feature/length scripts (on a TINY random
#          Qwen2 loaded in place of each named model, DRY_RUN_MODEL_OVERRIDE), the score replay code.
#   FAKE   every QuantiPhy VLM answer (label x log-normal noise, QUANTIPHY_FAKE_VLM=1), every LoRA
#          training run (placeholder adapter), the tiny validation videos, the previous run
#          (PREV_RESULTS) and the measurement-db tree (random Rasch responses, MEASUREMENT_DB_LOCAL).
#   skipped (exit 75) physics_official (needs github.com outside our repos) and honest_logs when
#          inspect_ai is not installed.
#
# Needs: a venv with numpy, pyarrow, torch (CPU), transformers, decord, imageio(+ffmpeg), mujoco,
# matplotlib, pytest, huggingface_hub; network access to huggingface.co. About 10-20 min on 4 CPUs.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${DRY_VENV:?set DRY_VENV to an existing virtualenv (see the header of this script)}"
export DRY_RUN=1
export DRY_REPOS="${DRY_REPOS:-$(cd "$HERE/../.." && pwd)}"
for r in ai-score-predictor honest-ai math-reasoning-detective physics-through-ai-eyes; do
  [ -d "$DRY_REPOS/$r" ] || { echo "missing $DRY_REPOS/$r (set DRY_REPOS to the folder holding all four clones)"; exit 2; }
done
export ROOT="${DRY_ROOT:-${TMPDIR:-/tmp}/four-repos-dry-run}"
export QP_ENV="$DRY_VENV" HONEST_ENV="$DRY_VENV"
export PYTHONPATH="$DRY_REPOS/physics-through-ai-eyes/src:$DRY_REPOS/math-reasoning-detective/src:$DRY_REPOS/honest-ai/src:$DRY_REPOS/ai-score-predictor/src"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}" PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"
export QUANTIPHY_FAKE_VLM=1 QUANTIPHY_OFFLINE_DATA=1
export DRY_RUN_MODEL_OVERRIDE="${DRY_RUN_MODEL_OVERRIDE:-trl-internal-testing/tiny-Qwen2ForCausalLM-2.5}"
export HONEST_MODEL="$DRY_RUN_MODEL_OVERRIDE" HONEST_MODEL_SMALL="$DRY_RUN_MODEL_OVERRIDE"
export HONEST_JUDGE="${DRY_JUDGE:-trl-internal-testing/tiny-Qwen3ForCausalLM}"
export SYNTH_TRAIN="${SYNTH_TRAIN:-8}" SYNTH_TEST="${SYNTH_TEST:-12}" MATH_N="${MATH_N:-12}" MATH_MAX_NEW="${MATH_MAX_NEW:-24}"
export MASK_N="${MASK_N:-24}" MASK_ARGS="${MASK_ARGS:---n-train 16 --n-arc 12 --max-new-tokens 12 --dtype fp32}"
export MASK_CHECK_ARGS="${MASK_CHECK_ARGS:---max-new-tokens 12 --dtype fp32}" SWAP_ARGS="${SWAP_ARGS:---dtype fp32}"
export PREV_RESULTS="$ROOT/fake_prev/20261211-201417" ADAPTER_DISTILL="$ROOT/adapters/fake_distill"
export MEASUREMENT_DB_LOCAL="$ROOT/data/fake_measurement_db"
export OUT="${OUT:-$ROOT/results/dry-$(date +%Y%m%d-%H%M%S)}"
export SYNTH="$ROOT/data/synth_mujoco" SYNTH_NP="$ROOT/data/synth" ADAPTER_CLEAN="$ROOT/adapters/clean_synth"
DATA="$ROOT/data/quantiphy-validation"
. "$DRY_VENV/bin/activate"
mkdir -p "$ROOT/data" "$OUT"
echo "▶ dry-run fixtures in $ROOT (FAKE, never results)"

# 1. Validation CSV (public, CC BY 4.0, downloaded, never committed) and tiny FAKE videos.
if [ ! -f "$DATA/validation_dataset.csv" ]; then
  if [ -n "${DRY_VALIDATION_CSV:-}" ]; then mkdir -p "$DATA"; cp "$DRY_VALIDATION_CSV" "$DATA/validation_dataset.csv"
  else python -c "from huggingface_hub import hf_hub_download as h; print(h('PaulineLi/QuantiPhy-validation', 'validation_dataset.csv', repo_type='dataset', local_dir='$DATA'))"; fi
fi
python -m physics_through_ai_eyes.dry_run videos --csv "$DATA/validation_dataset.csv" --video-dir "$DATA/validation_videos"

# 2. FAKE previous run: journals with the real layout, produced by the real validation script.
mkdir -p "$ADAPTER_DISTILL" && printf 'FAKE dry-run adapter\n' > "$ADAPTER_DISTILL/adapter_model.safetensors"
prev() {  # prev <name> [ENV=VALUE ...]
  local name="$1"; shift
  [ -f "$PREV_RESULTS/physics/$name/score.json" ] && return 0
  env QUANTIPHY_WORK="$PREV_RESULTS/physics/$name" QUANTIPHY_DATA="$DATA" QUANTIPHY_SKIP_INSTALL=1 "$@" \
    python "$DRY_REPOS/physics-through-ai-eyes/kaggle/run_validation.py" > "$ROOT/fake_prev_$name.log" 2>&1 \
    || { echo "fixture $name failed; see $ROOT/fake_prev_$name.log"; exit 1; }
}
prev sweep_ctx_f32_p262144 QUANTIPHY_CONTEXT=1 QUANTIPHY_FRAMES=32
prev sweep_ctx_f16_p262144 QUANTIPHY_CONTEXT=1 QUANTIPHY_FRAMES=16
prev sweep_q_f16_p262144 QUANTIPHY_FRAMES=16
prev sweep_q_f32_p262144 QUANTIPHY_FRAMES=32
prev distill_ctx_f32_p262144 QUANTIPHY_CONTEXT=1 QUANTIPHY_FRAMES=32 QUANTIPHY_ADAPTER="$ADAPTER_DISTILL"
echo "FAKE previous run made by cluster/dry_run.sh; no model was run" > "$PREV_RESULTS/FAKE_DRY_RUN.txt"
# No honest-ai Inspect logs: honest_logs is skipped cleanly unless inspect_ai is installed.

# 3. FAKE measurement-db tree for score_replay and the five R5 score stages.
[ -d "$MEASUREMENT_DB_LOCAL" ] || python -m physics_through_ai_eyes.dry_run measurement-db --root "$MEASUREMENT_DB_LOCAL"

# 4. The real driver.
echo "▶ bash run_all.sh (DRY_RUN=1) -> $OUT"
NO_COLOR=1 bash "$HERE/run_all.sh" > "$ROOT/dry_run_driver.log" 2>&1 || true

# 5. Report: every stage's exit code, plus outputs the end of the driver must leave behind.
python - "$OUT" <<'PY'
import pathlib, sys
out = pathlib.Path(sys.argv[1])
rows = [l.split("\t") for l in (out / "status.tsv").read_text().splitlines() if l.strip()]
bad = [r for r in rows if r[1] not in ("0", "75")]
for name, code, secs in rows:
    print(f"  {name:22s} {'ok' if code == '0' else 'skipped' if code == '75' else 'FAILED ' + code:10s} {secs:>5s} s")
need = ["SUMMARY.md", "plot_data.json", "paired_compare.md", "refinement.json"]
missing = [n for n in need if not (out / n).exists()]
plots = sorted(p.name for p in (out / "plots").rglob("*.png")) if (out / "plots").exists() else []
print(f"DRY RUN: {len(rows)} stages, {len(bad)} failed, {sum(r[1] == '75' for r in rows)} skipped; "
      f"{len(plots)} PNG figures; missing outputs: {missing or 'none'}")
sys.exit(1 if bad or missing else 0)
PY
