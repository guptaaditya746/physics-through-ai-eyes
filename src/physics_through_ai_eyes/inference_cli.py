"""Command line for answer-free QuantiPhy video inference."""
import argparse
from pathlib import Path

from .trackb_plan import BASE_MODEL_ID, INFERENCE


def _positive_int(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {text}")
    return value


def _even_frame_count(text):
    value = _positive_int(text)
    if value < 2 or value % 2:
        # The Qwen video processor groups frames in pairs (temporal patch size 2).
        raise argparse.ArgumentTypeError(f"--frames must be an even number >= 2, got {text}")
    return value


def build_parser():
    parser = argparse.ArgumentParser(description="Predict QuantiPhy quantities from videos.")
    parser.add_argument("--questions-csv", required=True, help="Answer-free input template")
    parser.add_argument("--video-dir", required=True, help="Directory containing benchmark videos")
    parser.add_argument("--base-model", default=BASE_MODEL_ID,
                        help="Local model directory or Hugging Face id (default: %(default)s)")
    parser.add_argument("--adapter", help="Optional local PEFT adapter directory")
    parser.add_argument("--output-csv", required=True, help="Where to write predictions")
    parser.add_argument("--journal-jsonl",
                        help="Per-row journal; an existing file is resumed (default: next to the CSV)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"],
                        help="auto: bf16 on GPUs with compute capability 8+, else fp16")
    parser.add_argument("--validation-data", action="store_true",
                        help="Input has label columns (validation split): drop them before inference")
    parser.add_argument("--accept-bare-number", action="store_true",
                        help="Read an answer with no unit as the unit the question asks for "
                             "(looser than the published recipe; useful without an adapter)")
    parser.add_argument("--frames", type=_even_frame_count, default=INFERENCE["frames"],
                        help="Frames decoded per video, even number (default: %(default)s); "
                             "short clips are capped at their own length")
    parser.add_argument("--max-pixels", type=_positive_int, default=INFERENCE["max_pixels"],
                        help="Pixel budget per frame before patching (default: %(default)s)")
    parser.add_argument("--with-context", action="store_true",
                        help="Put each row's prior (scale reference) and depth info before the question, "
                             "worded as the official benchmark does. Off by default: runs before "
                             "2026-12-12 did NOT show the model this information")
    parser.add_argument("--samples", type=_positive_int, default=1,
                        help="1 = greedy (default). N > 1 = N sampled answers (temperature 0.7, top-p 0.9) "
                             "per question; the prediction is their median and all samples go to the journal")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    # Heavy imports after argument parsing so --help and bad flags fail fast.
    from .model_inference import load_model, predict_rows
    from .submission import load_questions, read_header, write_predictions_csv

    output = Path(args.output_csv)
    journal = Path(args.journal_jsonl) if args.journal_jsonl else output.with_suffix(".journal.jsonl")
    rows = load_questions(args.questions_csv, args.video_dir,
                          drop_label_columns=args.validation_data)
    header = [c for c in read_header(args.questions_csv)
              if not (args.validation_data and c.casefold() in {"ground_truth_posterior", "answer", "ground_truth", "gt"})]
    print(f"settings: frames={args.frames} max_pixels={args.max_pixels} dtype={args.dtype} "
          f"context={'prior+depth' if args.with_context else 'question only'} "
          f"adapter={args.adapter or 'none'} samples={args.samples} bare_numbers={'accepted' if args.accept_bare_number else 'rejected'}",
          flush=True)
    from . import dry_run
    if dry_run.enabled():  # CPU dry run of the cluster driver: FAKE answers, see dry_run.py
        key = f"{output.parent.name}|{args.with_context}|{args.frames}|{args.samples}|{args.adapter or ''}"
        mi = dry_run.install_fake_inference(args.questions_csv, key)
        load_model, predict_rows = mi.load_model, mi.predict_rows
        print("QUANTIPHY_FAKE_VLM is set: answers are FAKE (label x noise), not model outputs", flush=True)
    model, processor = load_model(args.base_model, args.adapter, device=args.device, dtype=args.dtype)
    predictions = predict_rows(rows, model, processor, journal_path=journal,
                               require_unit=not args.accept_bare_number,
                               frames=args.frames, max_pixels=args.max_pixels,
                               with_context=args.with_context, samples=args.samples)
    written = write_predictions_csv(predictions, output, template_columns=header)
    print(f"Wrote {len(predictions)} rows to {written}; raw responses in {journal}")


if __name__ == "__main__":
    main()
