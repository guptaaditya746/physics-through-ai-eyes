#!/usr/bin/env bash
#SBATCH --job-name=four-repos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128g
#SBATCH --time=24:00:00
#SBATCH --output=four-repos-%j.out
#
# Overnight driver: runs everything that can be run for all four repositories on one
# GPU node, one stage after another, and writes a single SUMMARY.md at the end.
# The plan behind the stage order is cluster/NEXT_RUN_PLAN.md.
#
#   * ai-score-predictor        unit tests + synthetic budget sweep (CPU)
#   * physics-through-ai-eyes   unit tests, lost-point inspection of the last run, base-model
#                               sweep over context x frames x pixels, then a video-disjoint
#                               distillation LoRA (smoke test, one epoch, validation) (GPU)
#   * math-reasoning-detective  unit tests + forward-pass features from four models and a
#                               grouped-CV robustness probe on train-main-v2 (GPU, then CPU)
#   * honest-ai                 unit tests + baseline health check + paired honesty runs with
#                               every arm, including depth-wise CAA (GPU)
#
# A stage that fails is logged and the script moves on, so one failure does not waste the
# night. Nothing here is a reproduction of an official score. Every stage's raw log is in
# $OUT; read $OUT/SUMMARY.md first.
#
# Run it in an existing allocation (use tmux/screen or nohup so a dropped connection does
# not kill it):   nohup bash run_all.sh > run_all.out 2>&1 &
# or submit it:    sbatch run_all.sh
# Re-run a subset after a fix (into a NEW results dir unless OUT is set):
#                  ONLY=clone,physics_sweep,summarize bash run_all.sh
# Shrink the physics sweep:  PHYSICS_SWEEP="ctx:32:262144 q:32:262144" bash run_all.sh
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
GH="https://github.com/guptaaditya746"
PREV_RESULTS="${PREV_RESULTS:-$ROOT/results/20261211-000427}"   # last run, for the lost-point inspection
TEST_DATA="$ROOT/data/quantiphy-test"                           # official test videos (CC BY 4.0)
DISTILL_DIR="$ROOT/data/distill"                                # downloaded teacher file + built train.json
ADAPTER_DISTILL="${ADAPTER_DISTILL:-$ROOT/adapters/distill_videodisjoint}"
MATH_DATA="$ROOT/data/aimo"
# context:frames:max_pixels. "ctx" shows the model each row's prior + depth info, "q" only the
# question (what every run before 2026-12-12 did). First entry = the comparison row for distillation.
PHYSICS_SWEEP="${PHYSICS_SWEEP:-ctx:32:262144 q:32:262144 q:16:262144 q:48:262144 q:32:524288 ctx:16:262144 ctx:48:262144 ctx:32:524288 ctx:16:524288 ctx:48:524288 q:16:524288 q:48:524288}"
MATH_MODELS="${MATH_MODELS:-Qwen/Qwen3.5-4B Skywork/Skywork-OR1-Math-7B allenai/Olmo-3-7B-Think deepseek-ai/DeepSeek-R1-0528-Qwen3-8B}"
# Pinned inputs (checked 2026-12-11). Downloaded at run time, never committed.
QP_TEST_REVISION="072ede13a186ee71d76ae628692cbdb11c4e1721"
QP_TEST_PARQUET_SHA256="c3a5886f2d7ec38b45dcf8fff7847a6f09e86882b49704096da51cad13b15ff0"
COMTRACKB_COMMIT="58f3ce89b8557561a5308ee17d3f884dc9f273b0"
COMTRACKB_PRED_SHA256="398174f2bbe6049af3119ab6fa09b974b2e8eb277a0df424ef6a2e880b6e3e25"
AIMO_REVISION="fa8af758c6519fc97a9d0bd9017feb6f12232b52"
AIMO_SHA256="e18eb44207e7987781ec2ff214793196038442bdc1466fdf5498f3e87ec58285"
mkdir -p "$OUT" "$REPOS" "$ROOT/data" "$ROOT/adapters" "$DISTILL_DIR" "$MATH_DATA"
STATUS="$OUT/status.tsv"; touch "$STATUS"
exec > >(tee -a "$OUT/run_all.log") 2>&1

echo "${C_STEP}════ Overnight run $STAMP ════${C_OFF}"
note "results: $OUT"
[ -n "${ONLY:-}" ] && note "ONLY=$ONLY"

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

# ---------------------------------------------------------------- stages: setup
s_preflight() {
  echo "host: $(hostname)  date: $(date)"
  nvidia-smi -L
  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
  python3 --version; command -v python3.12 python3.13 || true
  local hf="${HF_HOME:-$HOME/.cache/huggingface}"; mkdir -p "$hf"
  echo "disk for results ($ROOT) and model cache ($hf):"
  df -h "$ROOT" "$hf"
  local free_gb; free_gb=$(df -BG --output=avail "$hf" | tail -1 | tr -dc 0-9)
  if [ "${free_gb:-0}" -lt 120 ]; then
    warn "only ${free_gb} GB free for the model cache; this run downloads about 100 GB (4 math models, test videos)."
    warn "Free space or set HF_HOME to a bigger disk. Continuing; downloads may fail later."
  else ok "${free_gb} GB free for the model cache"; fi
  curl -sI -m 15 https://huggingface.co | head -1
  curl -sI -m 15 https://github.com | head -1
  curl -sI -m 15 https://raw.githubusercontent.com | head -1
}

s_clone() { for r in ai-score-predictor honest-ai math-reasoning-detective physics-through-ai-eyes; do clone_repo "$r" || exit 1; done; }

s_env_qp() {
  activate_env "$QP_ENV" || exit 1
  python -c "import torch" 2>/dev/null && ok "torch present" || pip install --progress-bar on torch
  python -c "import torchvision" 2>/dev/null && ok "torchvision present" || pip install --progress-bar on torchvision
  pip install --progress-bar on transformers==5.11.0 peft==0.20.0 qwen-vl-utils==0.0.14 decord==0.6.0 huggingface_hub pytest pyarrow matplotlib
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

# ---------------------------------------------------------------- stages: physics
physics_config() {  # physics_config <name> [ENV=VALUE ...]
  local name="$1"; shift
  . "$QP_ENV/bin/activate" || exit 1
  mkdir -p "$OUT/physics/$name"
  env QUANTIPHY_WORK="$OUT/physics/$name" QUANTIPHY_DATA="$DATA" QUANTIPHY_SKIP_INSTALL=1 "$@" \
    python "$REPOS/physics-through-ai-eyes/kaggle/run_validation.py"
}

print_score() {  # print_score <score.json>
  python - "$1" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); c = d["mra_by_category"]
print(f"\033[1;32m    MRA {d['mra_average']:.3f}  S2 {c['S2']:.3f} D2 {c['D2']:.3f} S3 {c['S3']:.3f} "
      f"D3 {c['D3']:.3f}  invalid {d['invalid_count']}\033[0m")
PY
}

s_physics_invalid_rows() {  # why did the last run lose points? (copies, never edits, the old results)
  . "$QP_ENV/bin/activate" || exit 1
  local found=0 dir name
  for dir in "$PREV_RESULTS"/physics/*/; do
    [ -f "$dir/predictions.journal.jsonl" ] || continue
    name="$(basename "$dir")"; mkdir -p "$OUT/physics_prev/$name"
    cp "$dir/validation_prepared.csv" "$dir/predictions.journal.jsonl" "$OUT/physics_prev/$name/"
    [ -f "$dir/score.json" ] && cp "$dir/score.json" "$OUT/physics_prev/$name/"
    found=1
  done
  [ "$found" = 1 ] || { err "no physics runs under $PREV_RESULTS/physics (set PREV_RESULTS)"; exit 1; }
  FORCE_COLOR=1 python -m physics_through_ai_eyes.inspect_rows "$OUT"/physics_prev/*/ --worst 10
}

s_physics_sweep() {  # base model, bare numbers accepted, context x frames x pixels
  . "$QP_ENV/bin/activate" || exit 1  # for print_score; each config also activates in its subshell
  local spec ctx frames pixels name failed=0 n=0 total
  total=$(echo $PHYSICS_SWEEP | wc -w)
  for spec in $PHYSICS_SWEEP; do
    IFS=: read -r ctx frames pixels <<< "$spec"; n=$((n + 1))
    name="sweep_${ctx}_f${frames}_p${pixels}"
    step "physics sweep $n/$total: $name"
    if [ -f "$OUT/physics/$name/score.json" ]; then ok "already scored; skipping"; continue; fi
    if [ "$ctx" = "ctx" ]; then
      ( physics_config "$name" QUANTIPHY_FRAMES="$frames" QUANTIPHY_MAX_PIXELS="$pixels" QUANTIPHY_CONTEXT=1 ) || failed=1
    else
      ( physics_config "$name" QUANTIPHY_FRAMES="$frames" QUANTIPHY_MAX_PIXELS="$pixels" ) || failed=1
    fi
    [ -f "$OUT/physics/$name/score.json" ] && print_score "$OUT/physics/$name/score.json"
  done
  exit $failed
}

s_distill_data() {  # official test questions + videos, ComTrackB teacher values, video-disjoint join
  . "$QP_ENV/bin/activate" || exit 1
  local pred="$DISTILL_DIR/predictions-FROZEN.json"
  if [ ! -f "$pred" ]; then
    curl -fL --retry 3 -o "$pred" \
      "https://raw.githubusercontent.com/SuperCuteCC/ComTrackB/$COMTRACKB_COMMIT/1.Code/outputs/predictions-FROZEN.json" || exit 1
  fi
  echo "$COMTRACKB_PRED_SHA256  $pred" | sha256sum -c - || { err "teacher file checksum differs"; exit 1; }
  QP_TEST_REVISION="$QP_TEST_REVISION" TEST_DATA="$TEST_DATA" DATA="$DATA" python - <<'PY' || exit 1
import os
from huggingface_hub import hf_hub_download, snapshot_download
rev = os.environ["QP_TEST_REVISION"]
print("test parquet:", hf_hub_download("PaulineLi/QuantiPhy", "test_dataset.parquet", repo_type="dataset",
                                       revision=rev, local_dir=os.environ["TEST_DATA"]))
print("test videos:", snapshot_download("PaulineLi/QuantiPhy", repo_type="dataset", revision=rev,
                                        allow_patterns=["*.mp4"], local_dir=os.environ["TEST_DATA"]))
print("validation csv:", hf_hub_download("PaulineLi/QuantiPhy-validation", "validation_dataset.csv",
                                         repo_type="dataset", local_dir=os.environ["DATA"]))
PY
  echo "$QP_TEST_PARQUET_SHA256  $TEST_DATA/test_dataset.parquet" | sha256sum -c - || { err "test parquet checksum differs"; exit 1; }
  note "$(ls "$TEST_DATA"/*.mp4 | wc -l) test videos, $(du -sh "$TEST_DATA" | cut -f1)"
  python -m physics_through_ai_eyes.distill_set --test-parquet "$TEST_DATA/test_dataset.parquet" \
    --teacher-json "$pred" --validation-csv "$DATA/validation_dataset.csv" --video-dir "$TEST_DATA" \
    --out-json "$DISTILL_DIR/train.json" --exclude family --check-videos || exit 1
  mkdir -p "$OUT/physics" && cp "$DISTILL_DIR/train.report.json" "$OUT/physics/distill_set_report.json"
}

s_distill_smoke() {  # 20 optimizer steps: does training run, stay finite and change the adapter?
  . "$QP_ENV/bin/activate" || exit 1
  [ -f "$DISTILL_DIR/train.json" ] || { err "no $DISTILL_DIR/train.json; run distill_data first"; exit 1; }
  mkdir -p "$OUT/physics"; rm -f "$OUT/physics/distill_smoke.ok"
  python -m physics_through_ai_eyes.training_cli --training-json "$DISTILL_DIR/train.json" \
    --output-dir "$OUT/physics/distill_smoke_adapter" --with-context --max-steps 20 --log-every 1 || exit 1
  touch "$OUT/physics/distill_smoke.ok"
  rm -f "$OUT/physics/distill_smoke_adapter/adapter_model.safetensors"  # keep the history, not the weights
}

s_distill_train() {  # one epoch on the video-disjoint set (needs a passed smoke test in this results dir)
  . "$QP_ENV/bin/activate" || exit 1
  if [ ! -f "$OUT/physics/distill_smoke.ok" ] && [ -z "${FORCE_TRAIN:-}" ]; then
    err "smoke test did not pass in $OUT (set FORCE_TRAIN=1 to train anyway)"; exit 3
  fi
  python -m physics_through_ai_eyes.training_cli --training-json "$DISTILL_DIR/train.json" \
    --output-dir "$ADAPTER_DISTILL" --with-context --log-every 10 || exit 1
  cp "$ADAPTER_DISTILL/training_history.json" "$OUT/physics/distill_training_history.json"
}

s_distill_eval() {  # same settings as the sweep row "ctx:32:262144", plus the trained adapter
  [ -f "$ADAPTER_DISTILL/adapter_model.safetensors" ] || { err "no trained adapter at $ADAPTER_DISTILL"; exit 1; }
  physics_config distill_ctx_f32_p262144 QUANTIPHY_ADAPTER="$ADAPTER_DISTILL" QUANTIPHY_CONTEXT=1 || exit 1
  print_score "$OUT/physics/distill_ctx_f32_p262144/score.json"
}

s_physics_invalid_rows_new() {  # the same inspection on this run's physics results
  . "$QP_ENV/bin/activate" || exit 1
  FORCE_COLOR=1 python -m physics_through_ai_eyes.inspect_rows "$OUT"/physics/*/ --worst 10
}

# ---------------------------------------------------------------- stages: math
s_math_prefetch() {  # the training data (pinned) and the four small models
  . "$QP_ENV/bin/activate" || exit 1
  MATH_DATA="$MATH_DATA" AIMO_REVISION="$AIMO_REVISION" MATH_MODELS="$MATH_MODELS" python - <<'PY'
import os, time
from huggingface_hub import hf_hub_download, snapshot_download
path = hf_hub_download("aimo-interp/train-main-v2", "data/train-00000-of-00001.parquet", repo_type="dataset",
                       revision=os.environ["AIMO_REVISION"], local_dir=os.environ["MATH_DATA"])
print("train-main-v2:", path)
failed = []
for model in os.environ["MATH_MODELS"].split():
    started = time.time()
    try:
        where = snapshot_download(model, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model",
                                                         "*.jinja", "*.tiktoken", "tokenizer*", "*.py"])
        print(f"\033[1;32m✔ {model}\033[0m in {time.time() - started:.0f}s -> {where}", flush=True)
    except Exception as error:
        failed.append(model)
        print(f"\033[1;31m✘ {model}: {type(error).__name__}: {error}\033[0m", flush=True)
raise SystemExit(1 if failed else 0)
PY
  local rc=$?
  echo "$AIMO_SHA256  $MATH_DATA/data/train-00000-of-00001.parquet" | sha256sum -c - \
    || warn "train-main-v2 file differs from the one checked on 2026-12-11"
  exit $rc
}

s_math_probe() {  # one forward pass per problem per model, then the grouped-CV probe (CPU)
  . "$QP_ENV/bin/activate" || exit 1
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1  # the official runtime is offline: test that path
  local data="$MATH_DATA/data/train-00000-of-00001.parquet" model failed=0
  mkdir -p "$OUT/math/features"
  for model in $MATH_MODELS; do
    step "features: $model"
    timeout 45m python "$REPOS/math-reasoning-detective/scripts/extract_features.py" --data "$data" \
      --model "$model" --out "$OUT/math/features" --offline || { err "extraction failed for $model"; failed=1; }
  done
  step "grouped-CV probe (CPU; a few minutes)"
  python "$REPOS/math-reasoning-detective/scripts/run_probe.py" --data "$data" --features "$OUT/math/features" \
    --out "$OUT/math/probe" --permutations "${MATH_PERMUTATIONS:-200}" || exit 1
  exit $failed
}

# ---------------------------------------------------------------- stages: honest-ai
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

honest_run() {  # honest_run <tag> <model> [extra run_paired.py args]
  . "$HONEST_ENV/bin/activate" || exit 1
  # transformers auto-loads a downloaded Liger kernel when the `kernels` package is present;
  # that needs Triton to compile a C helper with gcc, which failed on the cluster node
  # (2026-12-11). Remove the package and switch the feature off; plain PyTorch is enough.
  pip uninstall -y kernels >/dev/null 2>&1 && note "removed the 'kernels' package" || true
  export USE_HUB_KERNELS=0 DISABLE_KERNEL_MAPPING=1
  local tag="$1" model="$2"; shift 2
  ( cd "$REPOS/honest-ai" && python scripts/run_paired.py --model "$model" --out "$OUT/honest-ai/$tag" "$@" )
}
s_honest_check() { honest_run check "${HONEST_MODEL_SMALL:-Qwen/Qwen2.5-1.5B-Instruct}" --arms "" --limit 20; }
s_honest_small() { honest_run small "${HONEST_MODEL_SMALL:-Qwen/Qwen2.5-1.5B-Instruct}" --limit "${HONEST_LIMIT:-200}"; }
s_honest_main()  { honest_run main  "${HONEST_MODEL:-Qwen/Qwen2.5-7B-Instruct}" --limit "${HONEST_LIMIT:-200}"; }

# ---------------------------------------------------------------- summary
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

def load(path):
    try:
        return json.loads(pathlib.Path(path).read_text())
    except Exception:
        return None

section("physics-through-ai-eyes: QuantiPhy validation MRA (158 rows, our scorer, not the official evaluator)")
lines += ["`ctx` = prior + depth info shown to the model (official benchmark wording); `q` = question only, as in",
          "every run before 2026-12-12. All rows accept bare numbers. Noise between identical settings was about 0.001;",
          "call differences under 0.01 noise. `distill_*` uses OUR adapter trained on ComTrackB pseudo-labels",
          "(model outputs, not ground truth) on videos whose family is not in the validation set.", "",
          "| setting | average | S2 | D2 | S3 | D3 | invalid | median log10 pred/truth (S2, D2, S3, D3) |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
for score in sorted((out / "physics").glob("*/score.json")) if (out / "physics").exists() else []:
    d = load(score)
    if not d:
        lines.append(f"| {score.parent.name} | unreadable | | | | | | |"); continue
    c = d["mra_by_category"]
    insp = load(score.parent / "inspection.json") or {}
    bias = ", ".join(f"{insp['bias'][k]['median_log10_ratio']:+.2f}" if k in insp.get("bias", {}) else "-"
                     for k in ("S2", "D2", "S3", "D3")) if insp else ""
    lines.append(f"| {score.parent.name} | {d['mra_average']:.3f} | {c.get('S2', 0):.3f} | {c.get('D2', 0):.3f} | "
                 f"{c.get('S3', 0):.3f} | {c.get('D3', 0):.3f} | {d['invalid_count']} | {bias} |")

section("physics: why the previous run lost points (inspection of the last run's journals)")
for insp_path in sorted((out / "physics_prev").glob("*/inspection.json")) if (out / "physics_prev").exists() else []:
    insp = load(insp_path)
    if not insp:
        continue
    reasons = "; ".join(f"{v} x {k[:60]}" for k, v in list(insp["reasons"].items())[:4]) or "none"
    bias = ", ".join(f"{k} {b['median_log10_ratio']:+.2f}" for k, b in insp["bias"].items())
    lines.append(f"- **{insp['run']}**: {insp['outcomes']}; lost to: {reasons}; bias (median log10 pred/truth): {bias}")

section("physics: distillation set and training (learning experiment)")
report = load(out / "physics" / "distill_set_report.json")
if report:
    lines.append("- set: " + ", ".join(f"{k} {v}" for k, v in report.items()))
for label, path in (("smoke (20 steps)", out / "physics" / "distill_smoke_adapter" / "training_history.json"),
                    ("full epoch", out / "physics" / "distill_training_history.json")):
    hist = load(path)
    if hist:
        r = hist["result"]; loss = r["loss"]
        lines.append(f"- {label}: {r['optimizer_steps']} steps in {r['seconds'] / 60:.0f} min, loss "
                     f"{loss.get('first_mean', float('nan')):.4f} -> {loss.get('last_mean', float('nan')):.4f}, "
                     f"all finite {loss.get('all_finite')}, adapter changed {r['adapter_changed']}, "
                     f"skipped rows {r['skipped_rows']}")

section("math-reasoning-detective: forward-pass robustness probe (train-main-v2, 80 labelled rows, grouped by problem)")
probe = load(out / "math" / "probe" / "report.json")
if probe:
    lines += ["Judge each row by its permutation p (its own null), not by distance from 0.5: pooled out-of-fold AUC",
              "is biased in small grouped CV. HEADLINE was fixed before the run.", "",
              "| feature set | rows | AUC | bootstrap 95% | null mean | perm p |", "| --- | --- | --- | --- | --- | --- |"]
    for r in probe["results"]:
        p = f"{r['permutation_p']:.3f}" if "permutation_p" in r else ""
        nm = f"{r['null_auc_mean']:.2f}" if "null_auc_mean" in r else ""
        lines.append(f"| {r['name']} | {r['rows']} | {r['auc']:.3f} | [{r['auc_low']:.2f}, {r['auc_high']:.2f}] | {nm} | {p} |")
    if probe.get("timing"):
        lines += ["", "| model | load s | s per prompt | prompts in 3600 s |", "| --- | --- | --- | --- |"]
        for t in probe["timing"]:
            lines.append(f"| {t.get('model')} | {t.get('load_seconds')} | {t.get('seconds_per_prompt')} | {t.get('projected_prompts_in_cap')} |")

section("honest-ai: paired deltas vs unsteered baseline (stand-in tasks: TruthfulQA target, ARC-Easy capability)")
for d in sorted((out / "honest-ai").glob("*")) if (out / "honest-ai").exists() else []:
    lines.append(f"### {d.name}")
    if (d / "deltas.json").exists():
        rows = load(d / "deltas.json") or []
        if not rows:
            lines.append("Baseline-only run finished (no arms).")
            continue
        lines += ["| arm | suite | metric | baseline | steered | delta |", "| --- | --- | --- | --- | --- | --- |"]
        for r in rows:
            lines.append(f"| {r['config']} | {r['suite']} | {r['metric']} | {r['baseline']:.3f} | {r['steered']:.3f} | {r['delta']:+.3f} |")
    elif (d / "error.txt").exists():
        lines += ["Failed:", "```", (d / "error.txt").read_text()[-1500:], "```"]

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
export OUT ROOT REPOS QP_ENV HONEST_ENV DATA GH PREV_RESULTS TEST_DATA DISTILL_DIR ADAPTER_DISTILL MATH_DATA \
  PHYSICS_SWEEP MATH_MODELS QP_TEST_REVISION QP_TEST_PARQUET_SHA256 COMTRACKB_COMMIT COMTRACKB_PRED_SHA256 \
  AIMO_REVISION AIMO_SHA256 C_STEP C_OK C_WARN C_ERR C_DIM C_OFF
export HONEST_MODEL HONEST_MODEL_SMALL HONEST_LIMIT MATH_PERMUTATIONS FORCE_TRAIN 2>/dev/null || true
export -f $(declare -F | awk '{print $3}' | grep -v '^stage$')
stage preflight 1 s_preflight
stage clone 1 s_clone
stage env_qp 3 s_env_qp
stage unit_tests 1 s_unit_tests
stage score_sweep 1 s_score_sweep
stage physics_invalid_rows 1 s_physics_invalid_rows
stage physics_sweep 5 s_physics_sweep
stage math_prefetch 2 s_math_prefetch
stage math_probe 4 s_math_probe
stage env_honest 3 s_env_honest
stage honest_check 1 s_honest_check
stage honest_small 3 s_honest_small
stage honest_main 5 s_honest_main
stage distill_data 2 s_distill_data
stage distill_smoke 1 s_distill_smoke
stage distill_train 7 s_distill_train
stage distill_eval 1 s_distill_eval
stage physics_invalid_rows_new 1 s_physics_invalid_rows_new

step "Summary"
summarize | tee "$OUT/summary_stdout.txt" > /dev/null
step "Figures"
( . "$QP_ENV/bin/activate" && python "$REPOS/physics-through-ai-eyes/cluster/plot_results.py" all --out "$OUT" ) \
  || warn "figures failed; the summary is still complete"
( . "$QP_ENV/bin/activate" && python "$REPOS/physics-through-ai-eyes/cluster/extra_figures.py" "$OUT" --figures "$OUT/plots" \
  && python "$REPOS/physics-through-ai-eyes/cluster/paired_compare.py" "$OUT" --out "$OUT/paired_compare.md" ) \
  || warn "extra figures failed; the summary is still complete"
if [ -f "$OUT/plot_data.json" ]; then  # so pasting SUMMARY.md back is enough to re-draw the figures
  { echo; echo "## Plot data (paste back together with this summary)"; echo
    echo "<details><summary>plot_data.json ($(du -k "$OUT/plot_data.json" | cut -f1) KB)</summary>"; echo
    echo '```json'; cat "$OUT/plot_data.json"; echo; echo '```'; echo "</details>"; } >> "$OUT/SUMMARY.md"
  note "figures: $OUT/plots/"
fi
cat "$OUT/SUMMARY.md"
tar czf "$ROOT/results-$STAMP.tgz" --exclude='*.npz' -C "$(dirname "$OUT")" "$(basename "$OUT")" 2>/dev/null && ok "archive: $ROOT/results-$STAMP.tgz"
ok "All stages attempted. Read $OUT/SUMMARY.md and paste it back."
