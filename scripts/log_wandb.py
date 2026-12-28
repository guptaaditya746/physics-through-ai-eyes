"""Send the clean model's training curve and the average scores to Weights & Biases. Never a question, an answer or a file name.

  WANDB_API_KEY=... python scripts/log_wandb.py --training-log clean_train.log      (needs: pip install wandb)

Reads results/clean_20261228.json, written by scripts/clean_summary.py. Running it again updates the same runs.
"""
import argparse
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
STEP = re.compile(r"step\s+(\d+)/\d+\s+loss\s+([\d.]+)\s+grad\s+([\d.]+)\s+lr\s+([\d.e+-]+)")


def curve(text):
    """(step, loss, gradient size, learning rate) for every line that the trainer printed."""
    return [(int(s), float(loss), float(grad), float(lr)) for s, loss, grad, lr in STEP.findall(text)]


def scores(result):
    """{model: {test: average score}}"""
    out = {}
    for test in ("benchmark_videos_32_frames", "benchmark_videos_16_frames", "simulated_scenes"):
        for model, value in result[test]["score"].items():
            out.setdefault(model, {})[f"score/{test}"] = value
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--training-log", required=True, type=pathlib.Path)
    points = curve(parser.parse_args().training_log.read_text(errors="replace"))
    result = json.loads((ROOT / "results" / "clean_20261228.json").read_text())
    import wandb

    quiet = wandb.Settings(console="off", save_code=False, disable_git=True, x_disable_meta=True, x_disable_stats=True, host="private")

    def start(run_id, name, group, config):
        return wandb.init(project="physics-through-ai-eyes", id=run_id, name=name, group=group, resume="allow", config=config, settings=quiet)

    with start("train-clean", "train: clean", "training", {"training_scenes": result["training_scenes"], "data": "own simulated scenes"}) as run:
        run.define_metric("*", step_metric="optimizer_step")
        for step, loss, grad, lr in points:
            run.log({"optimizer_step": step, "loss": loss, "gradient_size": grad, "learning_rate": lr})
    for model, values in scores(result).items():
        with start(f"test-{model}", f"test: {model}", "test", {"model": model}) as run:
            run.summary.update(values)
    print(f"sent {len(points)} training points and {len(scores(result))} models")


if __name__ == "__main__":
    main()
