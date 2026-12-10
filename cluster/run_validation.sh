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
RUN_DIR="${RUN_DIR:-$HOME/quantiphy-run}"
ENV_DIR="${ENV_DIR:-$HOME/qp-env}"
mkdir -p "$RUN_DIR"
exec > >(tee -a "$RUN_DIR/run.log") 2>&1

echo "== node / GPU"; hostname; nvidia-smi -L || echo "nvidia-smi failed"
echo "== network"; curl -sI -m 15 https://huggingface.co | head -1 || echo "no route to huggingface.co"

echo "== environment"
if [ ! -d "$ENV_DIR" ]; then python3 -m venv "$ENV_DIR" || { echo "venv failed"; exit 1; }; fi
. "$ENV_DIR/bin/activate"
python -c "import torch" 2>/dev/null || pip install -q torch
pip install -q transformers==5.11.0 peft==0.20.0 qwen-vl-utils==0.0.14 decord==0.6.0 huggingface_hub
pip install -q --no-deps "git+https://github.com/guptaaditya746/physics-through-ai-eyes.git"
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0), "free/total bytes", torch.cuda.mem_get_info())
PY

echo "== run"
export QUANTIPHY_WORK="$RUN_DIR" QUANTIPHY_SKIP_INSTALL=1
curl -sL https://raw.githubusercontent.com/guptaaditya746/physics-through-ai-eyes/main/kaggle/run_validation.py -o "$RUN_DIR/run_validation.py"
python "$RUN_DIR/run_validation.py"
status=$?

echo "== summary"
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
echo "Paste $RUN_DIR/summary.txt back for review."
