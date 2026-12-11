#!/usr/bin/env bash
#SBATCH --job-name=four-repos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96g
#SBATCH --time=24:00:00
#SBATCH --output=four-repos-%j.out
#
# Overnight driver: runs everything that can be run for all four repositories on one
# GPU node, one stage after another, and writes a single SUMMARY.md at the end.
#
#   * ai-score-predictor        unit tests + synthetic budget sweep (CPU)
#   * physics-through-ai-eyes   unit tests + QuantiPhy validation inference, 5 settings,
#                               including ComTrackB's published LoRA adapter (GPU)
#   * honest-ai                 unit tests + paired honesty run, all steering arms (GPU)
#   * math-reasoning-detective  unit tests + are_robust smoke runs with a real model (GPU)
#
# A stage that fails is logged and the script moves on, so one failure does not waste the
# night. Nothing here is a reproduction of an official score. Every stage's raw log is in
# $OUT; read $OUT/SUMMARY.md first.
#
# Run it in an existing allocation (use tmux/screen or nohup so a dropped connection does
# not kill it):   nohup bash run_all.sh > run_all.out 2>&1 &
# or submit it:    sbatch run_all.sh
set -u

if [ -z "${NO_COLOR:-}" ]; then
  C_STEP=$'\033[1;36m'; C_OK=$'\033[1;32m'; C_WARN=$'\033[1;33m'; C_ERR=$'\033[1;31m'; C_DIM=$'\033[2m'; C_OFF=$'\033[0m'
else
  C_STEP=; C_OK=; C_WARN=; C_ERR=; C_DIM=; C_OFF=
fi
step() { echo; echo "${C_STEP}[$(date +%H:%M:%S)] ▶ $*${C_OFF}"; }
ok()   { echo "${C_OK}[$(date +%H:%M:%S)] ✔ $*${C_OFF}"; }
warn() { echo "${C_WARN}[$(date +%H:%M:%S)] ⚠ $*${C_OFF}"; }
err()  { echo "${C_ERR}[$(date +%H:%M:%S)] ✘ $*${C_OFF}"; }
note() { echo "${C_DIM}    $*${C_OFF}"; }

ROOT="${ROOT:-$HOME/overnight}"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="${OUT:-$ROOT/results/$STAMP}"
REPOS="$ROOT/repos"
QP_ENV="${QP_ENV:-$HOME/qp-env}"            # physics + math + tests (reuses the earlier env)
HONEST_ENV="${HONEST_ENV:-$ROOT/env-honest}" # Steerability toolkit (needs Python 3.12+)
DATA="$ROOT/data/quantiphy-validation"
ADAPTER_DIR="$ROOT/adapters/comtrackb_final_lora"
GH="https://github.com/guptaaditya746"
mkdir -p "$OUT" "$REPOS" "$ROOT/data" "$ROOT/adapters"
STATUS="$OUT/status.tsv"; : > "$STATUS"
exec > >(tee -a "$OUT/run_all.log") 2>&1

echo "${C_STEP}════ Overnight run $STAMP ════${C_OFF}"
note "results: $OUT"

# ---------------------------------------------------------------- helpers
# stage <name> <max-hours> <function>: run in a subshell, log, time, record status.
stage() {
  local name="$1" hours="$2" fn="$3" start end code
  # ONLY="clone,honest_small" runs just those stages (a re-run after a fix).
  if [ -n "${ONLY:-}" ] && [[ ",$ONLY," != *",$name,"* ]]; then note "skipping $name (ONLY=$ONLY)"; return 0; fi
  step "STAGE $name (limit ${hours}h)"
  start=$(date +%s)
  timeout --foreground "${hours}h" bash -c "$fn" > "$OUT/$name.log" 2>&1
  code=$?
  end=$(date +%s)
  printf "%s\t%s\t%s\n" "$name" "$code" "$((end - start))" >> "$STATUS"
  if [ "$code" -eq 0 ]; then ok "$name finished in $(( (end - start) / 60 )) min  (log: $OUT/$name.log)"
  else err "$name exited with $code after $(( (end - start) / 60 )) min  (log: $OUT/$name.log)"; tail -5 "$OUT/$name.log" | sed 's/^/      /'; fi
  return 0
}

clone_repo() {  # clone_repo <name>: fresh shallow clone or hard reset of our own scratch copy
  local name="$1"
  if [ -d "$REPOS/$name/.git" ]; then
    git -C "$REPOS/$name" fetch --depth 1 origin main && git -C "$REPOS/$name" reset --hard origin/main
  else
    git clone --depth 1 "$GH/$name.git" "$REPOS/$name"
  fi
  echo "$name at $(git -C "$REPOS/$name" rev-parse --short HEAD)"
}

activate_env() {  # activate_env <dir> [python]: create if missing, then activate
  local dir="$1" py="${2:-python3}"
  if [ ! -d "$dir" ]; then "$py" -m venv "$dir" || return 1; ok "created venv $dir ($($py --version))"; else ok "reusing venv $dir"; fi
  . "$dir/bin/activate"
}

# ---------------------------------------------------------------- stages
s_preflight() {
  echo "host: $(hostname)  date: $(date)"
  nvidia-smi -L
  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
  python3 --version; command -v python3.12 python3.13 || true
  df -h "$ROOT" | tail -1
  curl -sI -m 15 https://huggingface.co | head -1
  curl -sI -m 15 https://github.com | head -1
  curl -sI -m 15 https://media.githubusercontent.com | head -1
}

s_clone() { for r in ai-score-predictor honest-ai math-reasoning-detective physics-through-ai-eyes; do clone_repo "$r" || exit 1; done; }

s_env_qp() {
  activate_env "$QP_ENV" || exit 1
  python -c "import torch" 2>/dev/null && ok "torch present" || pip install --progress-bar on torch
  python -c "import torchvision" 2>/dev/null && ok "torchvision present" || pip install --progress-bar on torchvision
  pip install --progress-bar on transformers==5.11.0 peft==0.20.0 qwen-vl-utils==0.0.14 decord==0.6.0 huggingface_hub pytest
  for r in physics-through-ai-eyes math-reasoning-detective ai-score-predictor; do
    pip install --no-deps --force-reinstall -e "$REPOS/$r" || exit 1
  done
  python - <<'PY'
import torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    free, total = torch.cuda.mem_get_info()
    print(torch.cuda.get_device_name(0), f"free {free/2**30:.1f} GiB of {total/2**30:.1f} GiB")
PY
}

s_unit_tests() {
  . "$QP_ENV/bin/activate" || exit 1
  local failed=0
  for r in ai-score-predictor honest-ai math-reasoning-detective physics-through-ai-eyes; do
    step "pytest $r"
    ( cd "$REPOS/$r" && PYTHONPATH=src python -m pytest -q -p no:cacheprovider tests ) || failed=1
  done
  exit $failed
}

s_score_sweep() {
  . "$QP_ENV/bin/activate" || exit 1
  mkdir -p "$OUT/ai-score-predictor"
  ( cd "$REPOS/ai-score-predictor" && python scripts/sweep.py --out "$OUT/ai-score-predictor/sweep.json" --seeds 20 )
  python "$REPOS/ai-score-predictor/submission/build_zip.py" "$OUT/ai-score-predictor/beta_binomial.zip"
}

s_adapter() {
  mkdir -p "$ADAPTER_DIR"
  local base="https://media.githubusercontent.com/media/SuperCuteCC/ComTrackB/main/1.Code/weights/final_lora"
  local raw="https://raw.githubusercontent.com/SuperCuteCC/ComTrackB/main/1.Code/weights/final_lora"
  curl -fL --retry 3 -o "$ADAPTER_DIR/adapter_model.safetensors" "$base/adapter_model.safetensors" || exit 1
  curl -fL --retry 3 -o "$ADAPTER_DIR/adapter_config.json" "$raw/adapter_config.json" || exit 1
  ls -l "$ADAPTER_DIR"
  local size; size=$(stat -c %s "$ADAPTER_DIR/adapter_model.safetensors")
  # A Git LFS pointer is ~130 bytes; the real adapter is ~130 MB.
  [ "$size" -gt 100000000 ] || { err "adapter is $size bytes: looks like an LFS pointer, not the weights"; exit 1; }
  ok "adapter downloaded ($size bytes). For local evaluation only: ComTrackB states no code license, so it is not bundled or redistributed."
}

physics_config() {  # physics_config <name> [ENV=VALUE ...]
  local name="$1"; shift
  . "$QP_ENV/bin/activate" || exit 1
  mkdir -p "$OUT/physics/$name"
  env QUANTIPHY_WORK="$OUT/physics/$name" QUANTIPHY_DATA="$DATA" QUANTIPHY_SKIP_INSTALL=1 "$@" \
    python "$REPOS/physics-through-ai-eyes/kaggle/run_validation.py"
}
s_physics_base_bare()  { physics_config base_bare_bf16; }
s_physics_base_strict(){ physics_config base_strict_bf16 QUANTIPHY_STRICT=1; }
s_physics_base_fp16()  { physics_config base_bare_fp16 QUANTIPHY_DTYPE=fp16; }
s_physics_adapter_bare()  { physics_config comtrackb_adapter_bare QUANTIPHY_ADAPTER="$ADAPTER_DIR"; }
s_physics_adapter_strict(){ physics_config comtrackb_adapter_strict QUANTIPHY_ADAPTER="$ADAPTER_DIR" QUANTIPHY_STRICT=1; }

s_env_honest() {
  local py; py="$(command -v python3.13 || command -v python3.12 || command -v python3)"
  note "using $py ($($py --version)); the toolkit needs Python 3.12 or newer"
  activate_env "$HONEST_ENV" "$py" || exit 1
  python -c "import torch" 2>/dev/null && ok "torch present" || pip install --progress-bar on torch
  pip install --progress-bar on "steerability @ git+https://github.com/generative-computing/steerability.git" \
      "inspect-ai>=0.3.262,<0.4.0" "inspect-evals>=0.18.0,<1.0.0" pytest || exit 1
  pip install --no-deps -e "$REPOS/honest-ai" || exit 1
  python - <<'PY'
import importlib.util
for m in ("steerability", "inspect_ai", "inspect_evals", "honest_ai"):
    print(m, "OK" if importlib.util.find_spec(m) else "MISSING")
PY
}

honest_run() {  # honest_run <tag> <model>
  . "$HONEST_ENV/bin/activate" || exit 1
  # transformers auto-loads a downloaded Liger kernel when the `kernels` package is present;
  # that needs Triton to compile a C helper with gcc, which failed on the cluster node
  # (2026-12-11). Remove the package and switch the feature off; plain PyTorch is enough.
  pip uninstall -y kernels >/dev/null 2>&1 && note "removed the 'kernels' package" || true
  export USE_HUB_KERNELS=0 DISABLE_KERNEL_MAPPING=1
  ( cd "$REPOS/honest-ai" && python scripts/run_paired.py --model "$2" --out "$OUT/honest-ai/$1" --limit "${HONEST_LIMIT:-200}" )
}
s_honest_main()  { honest_run main  "${HONEST_MODEL:-Qwen/Qwen2.5-7B-Instruct}"; }
s_honest_small() { honest_run small "${HONEST_MODEL_SMALL:-Qwen/Qwen2.5-1.5B-Instruct}"; }

math_prefetch() {
  . "$QP_ENV/bin/activate" || exit 1
  python - <<PY
from huggingface_hub import snapshot_download
print(snapshot_download("${MATH_MODEL:-Qwen/Qwen3.5-4B}"))
PY
}
math_run() {  # math_run <tag> <originals> <variants> <tokens> <budget-seconds>
  . "$QP_ENV/bin/activate" || exit 1
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1  # the official runtime is offline: test that path
  ( cd "$REPOS/math-reasoning-detective" && \
    H22_ORIGINAL_SAMPLES="$2" H22_VARIANT_SAMPLES="$3" H22_MAX_NEW_TOKENS="$4" H22_TIME_BUDGET="$5" \
    python scripts/smoke_run.py --model "${MATH_MODEL:-Qwen/Qwen3.5-4B}" --out "$OUT/math/$1" )
}
s_math_fast() { math_run fast 2 1 1024 600; }
s_math_full() { math_run full 4 2 4096 2400; }

summarize() {
  . "$QP_ENV/bin/activate" 2>/dev/null
  OUT="$OUT" python - <<'PY'
import csv, json, os, pathlib
out = pathlib.Path(os.environ["OUT"])
lines = ["# Overnight run summary", "", f"Results directory: `{out}`", "",
         "Nothing here reproduces an official score. Synthetic and stand-in tasks are labelled as such.", "",
         "## Stage status", "", "| stage | exit | minutes |", "| --- | --- | --- |"]
for row in csv.reader((out / "status.tsv").open(), delimiter="\t"):
    if row:
        lines.append(f"| {row[0]} | {'ok' if row[1] == '0' else 'FAILED (' + row[1] + ')'} | {int(row[2]) // 60} |")

def section(title):
    lines.extend(["", f"## {title}", ""])

section("physics-through-ai-eyes: QuantiPhy validation MRA (158 rows, our scorer, not the official evaluator)")
lines += ["| setting | average | S2 | D2 | S3 | D3 | invalid |", "| --- | --- | --- | --- | --- | --- | --- |"]
for score in sorted((out / "physics").glob("*/score.json")) if (out / "physics").exists() else []:
    try:
        d = json.loads(score.read_text()); c = d["mra_by_category"]
        lines.append(f"| {score.parent.name} | {d['mra_average']:.3f} | {c.get('S2', 0):.3f} | {c.get('D2', 0):.3f} | "
                     f"{c.get('S3', 0):.3f} | {c.get('D3', 0):.3f} | {d['invalid_count']} |")
    except Exception as e:
        lines.append(f"| {score.parent.name} | unreadable: {e} | | | | | |")

section("honest-ai: paired deltas vs unsteered baseline (stand-in tasks: TruthfulQA target, ARC-Easy capability)")
for d in sorted((out / "honest-ai").glob("*")) if (out / "honest-ai").exists() else []:
    lines.append(f"### {d.name}")
    if (d / "deltas.json").exists():
        lines += ["| arm | suite | metric | baseline | steered | delta |", "| --- | --- | --- | --- | --- | --- |"]
        for r in json.loads((d / "deltas.json").read_text()):
            lines.append(f"| {r['config']} | {r['suite']} | {r['metric']} | {r['baseline']:.3f} | {r['steered']:.3f} | {r['delta']:+.3f} |")
    elif (d / "error.txt").exists():
        lines += ["Failed:", "```", (d / "error.txt").read_text()[-1500:], "```"]

section("math-reasoning-detective: are_robust smoke runs (8 easy problems, unlabelled)")
for d in sorted((out / "math").glob("*")) if (out / "math").exists() else []:
    if (d / "summary.json").exists():
        s = json.loads((d / "summary.json").read_text())
        lines.append(f"- **{d.name}**: {s['seconds']}s, settings {s['settings']}, real score on "
                     f"{s['problems_with_real_score']}/{s['problems']} problems, neutral default on "
                     f"{s['problems_on_neutral_default']}, all bool: {s['all_bool']}, predictions {s['predictions']}")
    elif (d / "error.txt").exists():
        lines += [f"- **{d.name}** failed:", "```", (d / "error.txt").read_text()[-1500:], "```"]

section("ai-score-predictor: synthetic budget sweep (lower ALC Brier is better; 20 seeds each)")
sweep = out / "ai-score-predictor" / "sweep.json"
if sweep.exists():
    lines += ["| models x benchmarks | items | constant 0.5 | empirical mean | beta-binomial | beta-binomial wins |", "| --- | --- | --- | --- | --- | --- |"]
    for r in json.loads(sweep.read_text()):
        m = r["mean_alc_brier"]
        lines.append(f"| {r['models']}x{r['benchmarks']} | {r['items']} | {m['constant_0.5']:.4f} | {m['empirical_mean']:.4f} | "
                     f"{m['beta_binomial']:.4f} | {r['wins']['beta_binomial']}/{r['seeds']} |")
(out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
PY
}

# ---------------------------------------------------------------- run order
# Each stage runs in its own `bash -c` (so `timeout` can stop it); give it all helpers.
export OUT ROOT REPOS QP_ENV HONEST_ENV DATA ADAPTER_DIR GH C_STEP C_OK C_WARN C_ERR C_DIM C_OFF
export HONEST_MODEL HONEST_MODEL_SMALL HONEST_LIMIT MATH_MODEL 2>/dev/null || true
export -f $(declare -F | awk '{print $3}' | grep -v '^stage$')
stage preflight 1 s_preflight
stage clone 1 s_clone
stage env_qp 3 s_env_qp
stage unit_tests 1 s_unit_tests
stage score_sweep 1 s_score_sweep
stage adapter_download 1 s_adapter
stage physics_base_bare 3 s_physics_base_bare
stage physics_adapter_bare 3 s_physics_adapter_bare
stage physics_base_strict 3 s_physics_base_strict
stage physics_adapter_strict 3 s_physics_adapter_strict
stage physics_base_fp16 3 s_physics_base_fp16
stage math_prefetch 2 math_prefetch
stage math_fast 2 s_math_fast
stage math_full 3 s_math_full
stage env_honest 3 s_env_honest
stage honest_small 3 s_honest_small
stage honest_main 5 s_honest_main

step "Summary"
summarize | tee "$OUT/summary_stdout.txt" > /dev/null
cat "$OUT/SUMMARY.md"
tar czf "$ROOT/results-$STAMP.tgz" -C "$ROOT/results" "$STAMP" 2>/dev/null && ok "archive: $ROOT/results-$STAMP.tgz"
ok "All stages attempted. Read $OUT/SUMMARY.md and paste it back."
