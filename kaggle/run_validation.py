"""QuantiPhy validation inference and MRA scoring (written for Kaggle, usable elsewhere).

Runs the base model WITHOUT an adapter and accepts bare numbers as the requested unit, so the result is a baseline for this repo's
prompt, not a reproduction of any team's score. Needs a GPU and Internet.
Outputs go to the work directory (default /kaggle/working): predictions.csv, predictions.journal.jsonl,
score.json and settings.json.

Optional environment variables: QUANTIPHY_DTYPE (auto/bf16/fp16), QUANTIPHY_STRICT=1 (reject bare
numbers), QUANTIPHY_ADAPTER (PEFT adapter directory), QUANTIPHY_FRAMES (even frame count, default 32),
QUANTIPHY_MAX_PIXELS (per-frame pixel budget, default 262144), QUANTIPHY_CONTEXT=1 (show the model each
row's prior and depth info; runs before 2026-12-12 did not), QUANTIPHY_SAMPLES=N (median of N sampled answers),
QUANTIPHY_OFFLINE_DATA=1 (use the existing validation folder), QUANTIPHY_FRAME_ORDER=shuffle|reverse
(R6 temporal-order intervention), QUANTIPHY_FAKE_VLM=1 (CPU dry run only:
FAKE answers from the labels, see src/physics_through_ai_eyes/dry_run.py).
"""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

# Defaults suit Kaggle. Elsewhere set QUANTIPHY_WORK to an output directory and
# QUANTIPHY_SKIP_INSTALL=1 once the dependencies are installed.
WORK = Path(os.environ.get("QUANTIPHY_WORK", "/kaggle/working"))
DATA = Path(os.environ.get("QUANTIPHY_DATA", str(WORK / "quantiphy-validation")))


def run(*command):
    print("+", " ".join(command), flush=True)
    subprocess.check_call(list(command))


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    fake = os.environ.get("QUANTIPHY_FAKE_VLM", "") not in ("", "0")  # CPU dry run (cluster/dry_run.sh)
    if not fake:
        run("nvidia-smi")
    if not os.environ.get("QUANTIPHY_SKIP_INSTALL"):
        # Keep the existing torch; install only what the video path needs.
        run(sys.executable, "-m", "pip", "install",
            "transformers==5.11.0", "peft==0.20.0", "qwen-vl-utils==0.0.14", "decord==0.6.0",
            "huggingface_hub")
        run(sys.executable, "-m", "pip", "install", "--no-deps",
            "git+https://github.com/guptaaditya746/physics-through-ai-eyes.git")

    if fake:
        print("QUANTIPHY_FAKE_VLM is set: FAKE answers, no model, no GPU", flush=True)
    import torch
    import transformers
    print("torch", torch.__version__, "transformers", transformers.__version__,
          "cuda", torch.cuda.is_available(), flush=True)
    from huggingface_hub import snapshot_download
    from physics_through_ai_eyes.answer_contract import requested_unit

    if not (os.environ.get("QUANTIPHY_OFFLINE_DATA") and (DATA / "validation_dataset.csv").exists()):
        snapshot_download("PaulineLi/QuantiPhy-validation", repo_type="dataset", local_dir=str(DATA))

    # A few published validation questions state no unit. Give "...diameter..." rows the
    # metre unit the test-set wording uses; drop any other unit-less row and say so.
    with (DATA / "validation_dataset.csv").open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames) + ["unit"]
        rows = []
        for row in reader:
            try:
                requested_unit(row["question"])
                row["unit"] = ""
            except ValueError:
                if "diameter" in row["question"].lower():
                    row["unit"] = "m"
                    print("unit set to m for:", row["question"])
                else:
                    print("DROPPED (no unit):", row["question"])
                    continue
            rows.append(row)
    prepared = WORK / "validation_prepared.csv"
    with prepared.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "rows prepared", flush=True)

    command = [sys.executable, "-m", "physics_through_ai_eyes.inference_cli",
               "--questions-csv", str(prepared),
               "--video-dir", str(DATA / "validation_videos"),
               "--output-csv", str(WORK / "predictions.csv"),
               "--validation-data", "--dtype", os.environ.get("QUANTIPHY_DTYPE", "auto")]
    if not os.environ.get("QUANTIPHY_STRICT"):
        command.append("--accept-bare-number")
    if os.environ.get("QUANTIPHY_ADAPTER"):
        command += ["--adapter", os.environ["QUANTIPHY_ADAPTER"]]
    if os.environ.get("QUANTIPHY_FRAMES"):
        command += ["--frames", os.environ["QUANTIPHY_FRAMES"]]
    if os.environ.get("QUANTIPHY_MAX_PIXELS"):
        command += ["--max-pixels", os.environ["QUANTIPHY_MAX_PIXELS"]]
    if os.environ.get("QUANTIPHY_CONTEXT"):
        command.append("--with-context")
    if os.environ.get("QUANTIPHY_SAMPLES"):
        command += ["--samples", os.environ["QUANTIPHY_SAMPLES"]]
    settings = {key: os.environ.get(key) for key in (
        "QUANTIPHY_DTYPE", "QUANTIPHY_STRICT", "QUANTIPHY_ADAPTER", "QUANTIPHY_FRAMES", "QUANTIPHY_MAX_PIXELS",
        "QUANTIPHY_CONTEXT", "QUANTIPHY_SAMPLES", "QUANTIPHY_FAKE_VLM", "QUANTIPHY_FRAME_ORDER")}
    (WORK / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    run(*command)
    print("+ scoring", flush=True)
    scored = subprocess.run(
        [sys.executable, "-m", "physics_through_ai_eyes.evaluation_cli",
         "--predictions-csv", str(WORK / "predictions.csv"), "--labels-csv", str(prepared)],
        check=True, capture_output=True, text=True)
    print(scored.stdout)
    (WORK / "score.json").write_text(scored.stdout, encoding="utf-8")


if __name__ == "__main__":
    main()
