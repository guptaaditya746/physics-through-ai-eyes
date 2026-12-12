"""Command line for answer-only video-model fine-tuning."""
import argparse
import json
import sys

from .trackb_plan import BASE_MODEL_ID


def build_parser():
    parser = argparse.ArgumentParser(description="Fine-tune a video model with answer-only LoRA.")
    parser.add_argument("--base-model", default=BASE_MODEL_ID)
    parser.add_argument("--training-json", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--initial-adapter")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-steps", type=int, help="Stop after this many optimizer steps (smoke test)")
    parser.add_argument("--with-context", action="store_true",
                        help="Train on prompts that include the prior and depth info (see inference --with-context)")
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--require-loss-drop", action="store_true",
                        help="Exit 2 unless losses are finite, the adapter changed and the last-window "
                             "loss is below the first-window loss (smoke-test check)")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    from . import dry_run
    if dry_run.enabled():  # CPU dry run: a FAKE history and placeholder adapter, no model
        rows = len(json.loads(open(args.training_json, encoding="utf-8").read()))
        result = dry_run.fake_training(args.output_dir, args.max_steps, rows)
        print(json.dumps(result, indent=2))
        print("QUANTIPHY_FAKE_VLM is set: training was FAKED")
        return 0
    from .training import train_lora

    result = train_lora(
        args.base_model,
        args.training_json,
        args.output_dir,
        initial_adapter=args.initial_adapter,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        max_steps=args.max_steps,
        with_context=args.with_context,
        log_every=args.log_every,
    )
    print(json.dumps(result, indent=2))
    loss = result["loss"]
    healthy = loss.get("all_finite") and result["adapter_changed"]
    if not healthy:
        print("\033[1;31m✘ training is not healthy: non-finite loss or adapter unchanged\033[0m")
        return 2
    if args.require_loss_drop and not loss.get("change", 0) < 0:
        print(f"\033[1;33m⚠ loss did not drop ({loss['first_mean']:.4f} -> {loss['last_mean']:.4f})\033[0m")
        return 2
    print(f"\033[1;32m✔ training healthy: loss {loss.get('first_mean', float('nan')):.4f} -> "
          f"{loss.get('last_mean', float('nan')):.4f}, adapter changed\033[0m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
