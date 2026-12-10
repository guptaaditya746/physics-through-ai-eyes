# Implementation

## Included flows

- `model_inference.py` loads a local vision-language model with an optional PEFT adapter, samples frames, predicts one item at a time, checks the requested unit, rejects malformed or truncated answers, and allows one retry.
- `training.py` provides answer-only LoRA fine-tuning for rows containing a video path, question, and training answer.
- `submission.py` loads an answer-free CSV template and writes predictions in its row order.
- `answer_contract.py` parses one numeric value and checks its unit.
- `tracking.py` estimates speed or acceleration from tracked pixel positions and a known reference length.
- `mra.py` calculates the benchmark's Mean Relative Accuracy and the equal-weight mean across S2, D2, S3, and D3.
- Kedro pipelines expose answer validation, motion estimation, and validation-set scoring.

The code uses the documented ComTrackB recipe as a reference. It is an independent learning implementation and has not been run or compared against the participant's outputs. The base checkpoint, adapter, videos, and training labels are not included.

## Setup and inference

Install the package and optional model dependencies:

```bash
pip install -e ".[video]"
quantiphy-predict --questions-csv path/to/answer-free-template.csv \
  --video-dir path/to/videos \
  --base-model path/to/vision-language-model \
  --adapter path/to/lora-adapter \
  --output-csv data/07_model_output/predictions.csv
```

The CSV needs an identifier in its first column, plus `video_id` and `question`. The question must specify one supported unit. Videos default to `<video_id>.mp4` under `--video-dir`; provide a `video` or `video_path` column to select another relative path. Inputs containing non-empty ground-truth columns are rejected.

## Training

Training input is a JSON list of rows with unique `item_id`, `video_path`, `question`, and `answer`. Use only the training split. If `answer` contains teacher-generated pseudo-labels, record that fact and do not describe them as ground truth.

```bash
quantiphy-train --base-model path/to/vision-language-model \
  --training-json path/to/training-rows.json \
  --output-dir data/06_models/lora-adapter
```

The hyperparameter record in `trackb_plan.py` summarizes the published method settings. The training module defaults to that recorded recipe; it does not recreate the original team's prepared data or weights.

## Scoring and limits

Use the `evaluation` Kedro pipeline only with a validation split containing `parsed_value`, `ground_truth_posterior`, and category labels. The hidden test labels must never be used for tuning. For leaderboard submission, match the official template and use the [official evaluator](https://github.com/PaulineLi/QuantiPhy/blob/main/evaluator.py).

To score local predictions on validation data:

```bash
quantiphy-score --predictions-csv path/to/predictions.csv \
  --labels-csv path/to/validation-labels.csv
```

The pipeline is intentionally not described as an exact reproduction: model-specific video processing may need adjustment for the chosen checkpoint, and this code has not been run. The ComTrackB repository is linked as the published source of the high-level recipe; its code and artifacts are not included.
