#!/usr/bin/env bash
# One-shot QuantiPhy validation run for a Slurm GPU node.
#
#   srun --gres=gpu:1 --cpus-per-task=8 --mem=48g --time=04:00:00 --pty bash -l
#   bash run_validation.sh
# or: sbatch --gres=gpu:1 --cpus-per-task=8 --mem=48g --time=04:00:00 run_validation.sh
#
# Everything is logged to $RUN_DIR/run.log and a short report is written to
# $RUN_DIR/summary.txt: paste that file back for review. The model runs WITHOUT an
# adapter, so the score is a baseline for this repository's prompt. Not yet run.
set -u
# Colourful, chatty output. Colours switch off if you set NO_COLOR=1.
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
RUN_DIR="${RUN_DIR:-$HOME/quantiphy-run}"
ENV_DIR="${ENV_DIR:-$HOME/qp-env}"
mkdir -p "$RUN_DIR"
exec > >(tee -a "$RUN_DIR/run.log") 2>&1

step "Node and GPU"; hostname; nvidia-smi -L || err "nvidia-smi failed"
note "A MIG 3g.20gb line means you have a 20 GB slice, not the whole card."
step "Network check (huggingface.co)"
if curl -sI -m 15 https://huggingface.co | head -1; then ok "Hugging Face reachable"; else err "no route to huggingface.co; downloads will fail"; fi

step "Python environment in $ENV_DIR"
note "pip output is shown in full. torch is ~2-3 GB, so this step can take 5-15 minutes."
if [ ! -d "$ENV_DIR" ]; then python3 -m venv "$ENV_DIR" || { err "venv creation failed"; exit 1; }; ok "created venv"; else ok "reusing existing venv"; fi
. "$ENV_DIR/bin/activate"
python --version
python -c "import torch" 2>/dev/null && ok "torch already installed" || { step "Installing torch"; pip install --progress-bar on torch; }
step "Installing transformers, peft, qwen-vl-utils, decord, huggingface_hub"
note "If decord starts compiling (gcc/cmake lines), it has no wheel for this Python; tell me the version above."
python -c "import torchvision" 2>/dev/null && ok "torchvision already installed" || { step "Installing torchvision (the Qwen video processor requires it)"; pip install --progress-bar on torchvision; }
pip install --progress-bar on transformers==5.11.0 peft==0.20.0 qwen-vl-utils==0.0.14 decord==0.6.0 huggingface_hub
step "Installing the project from GitHub (latest main)"
pip install --no-deps "git+https://github.com/guptaaditya746/physics-through-ai-eyes.git"
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0), "free/total bytes", torch.cuda.mem_get_info())
PY

step "Running validation inference + scoring (model download is ~10 GB the first time)"
export QUANTIPHY_WORK="$RUN_DIR" QUANTIPHY_SKIP_INSTALL=1
curl -sL https://raw.githubusercontent.com/guptaaditya746/physics-through-ai-eyes/main/kaggle/run_validation.py -o "$RUN_DIR/run_validation.py"
python "$RUN_DIR/run_validation.py"
status=$?

step "Writing summary"
{
  echo "exit status: $status"
  echo "--- GPU / versions"; nvidia-smi -L; grep -E "^torch |free/total" "$RUN_DIR/run.log" | head -3
  echo "--- score"
  python - <<'PY'
import json, re, pathlib
import os
text = (pathlib.Path(os.environ["QUANTIPHY_WORK"]) / "run.log").read_text()
start = text.rfind('{\n  "n"')
if start >= 0:
    report = json.JSONDecoder().raw_decode(text[start:])[0]
    report.pop("rows", None)
    print(json.dumps(report, indent=1))
else:
    print("no score report found")
PY
  echo "--- statuses"
  python - <<'PY'
import json, collections, os, pathlib
path = pathlib.Path(os.environ["QUANTIPHY_WORK"]) / "predictions.journal.jsonl"
if path.exists():
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    print(collections.Counter(r["status"].split(":")[0] for r in rows))
    for r in rows[:5]:
        print(r["item_id"], repr(r["raw_response"]), r["status"])
    errors = [r for r in rows if r["status"].startswith("error")][:3]
    for r in errors:
        print("ERROR", r["item_id"], r["status"])
else:
    print("no journal")
PY
  echo "--- last 25 log lines"; tail -25 "$RUN_DIR/run.log"
} > "$RUN_DIR/summary.txt" 2>&1
if [ "$status" -eq 0 ]; then ok "Finished. Paste $RUN_DIR/summary.txt back for review."; else err "Run exited with status $status. Paste $RUN_DIR/summary.txt back for review."; fi
