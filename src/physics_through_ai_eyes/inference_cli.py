"""Command line for answer-free QuantiPhy video inference."""
import argparse
from .model_inference import load_model, predict_rows
from .submission import load_questions, write_predictions_csv


def main():
    parser = argparse.ArgumentParser(description="Predict QuantiPhy quantities from videos.")
    parser.add_argument("--questions-csv", required=True, help="Answer-free input template")
    parser.add_argument("--video-dir", required=True, help="Directory containing benchmark videos")
    parser.add_argument("--base-model", required=True, help="Local model directory or model identifier")
    parser.add_argument("--adapter", help="Optional local PEFT adapter directory")
    parser.add_argument("--output-csv", required=True, help="Where to write predictions")
    parser.add_argument("--model-name", default="learning-reproduction")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    rows = load_questions(args.questions_csv, args.video_dir)
    model, processor = load_model(args.base_model, args.adapter, device=args.device)
    predictions = predict_rows(rows, model, processor)
    output = write_predictions_csv(
        predictions,
        args.output_csv,
        model_name=args.model_name,
    )
    print(f"Wrote {len(predictions)} rows to {output}")


if __name__ == "__main__":
    main()
