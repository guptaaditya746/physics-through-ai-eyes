"""Kaggle script: QuantiPhy validation inference and MRA scoring on a free GPU.

Runs the base model WITHOUT an adapter, so the result is a baseline for this repo's
prompt, not a reproduction of any team's score. Needs GPU and Internet enabled.
Outputs go to /kaggle/working: predictions.csv, predictions.journal.jsonl, score.json.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

WORK = Path("/kaggle/working")
DATA = WORK / "quantiphy-validation"


def run(*command):
    print("+", " ".join(command), flush=True)
    subprocess.check_call(list(command))


def main():
    run("nvidia-smi")
    # Keep Kaggle's own torch; install only what the video path needs.
    run(sys.executable, "-m", "pip", "install", "-q",
        "transformers==5.11.0", "peft==0.20.0", "qwen-vl-utils==0.0.14", "decord==0.6.0",
        "huggingface_hub")
    run(sys.executable, "-m", "pip", "install", "-q", "--no-deps",
        "git+https://github.com/guptaaditya746/physics-through-ai-eyes.git")

    import torch
    import transformers
    print("torch", torch.__version__, "transformers", transformers.__version__,
          "cuda", torch.cuda.is_available(), flush=True)
    from huggingface_hub import snapshot_download
    from physics_through_ai_eyes.answer_contract import requested_unit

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

    run(sys.executable, "-m", "physics_through_ai_eyes.inference_cli",
        "--questions-csv", str(prepared),
        "--video-dir", str(DATA / "validation_videos"),
        "--output-csv", str(WORK / "predictions.csv"),
        "--validation-data")
    run(sys.executable, "-m", "physics_through_ai_eyes.evaluation_cli",
        "--predictions-csv", str(WORK / "predictions.csv"),
        "--labels-csv", str(prepared))


if __name__ == "__main__":
    main()
