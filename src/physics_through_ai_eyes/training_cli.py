"""Command line for answer-only video-model fine-tuning."""
import argparse
from .trackb_plan import BASE_MODEL_ID
from .training import train_lora


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a video model with answer-only LoRA.")
    parser.add_argument("--base-model", default=BASE_MODEL_ID)
    parser.add_argument("--training-json", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--initial-adapter")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    result = train_lora(
        args.base_model,
        args.training_json,
        args.output_dir,
        initial_adapter=args.initial_adapter,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
    )
    print(result)


if __name__ == "__main__":
    main()
