# Implementation

## Included flows

- `prompting.py` builds the one prompt used by both training and inference, with thinking disabled and an empty think block appended (the base checkpoint's chat template ignores `enable_thinking`).
- `video_input.py` decodes up to 32 frames (16 for training) and builds the timing metadata. The metadata `fps` is the video's native frame rate from the CSV `fps` column, because frame timestamps are computed from it.
- `model_inference.py` loads the model with an optional PEFT adapter, predicts one item at a time, checks the requested unit, rejects malformed or truncated answers, allows one retry, and can resume from a per-row journal.
- `training.py` provides answer-only LoRA fine-tuning for rows containing a video path, question, and training answer.
- `submission.py` loads an answer-free CSV template and writes predictions in its row order.
- `answer_contract.py` parses one numeric value and checks its unit.
- `tracking.py` estimates speed or acceleration from tracked pixel positions and a known reference length.
- `intervals.py` gives 95% intervals for a paired difference, drawing whole videos instead of single questions.
- `mra.py` calculates the benchmark's Mean Relative Accuracy and the equal-weight mean across S2, D2, S3, and D3.
- Kedro pipelines expose answer validation, motion estimation, and validation-set scoring.

**Base model.** The default is the public `MirroS-Lab/Code-as-World-VL-4B` checkpoint at the revision pinned in `trackb_plan.py`, the one ComTrackB reports using. Its card declares Apache-2.0 and names Qwen/Qwen3.5-4B as upstream. Passing another path or id disables the revision pin.

**Differences from ComTrackB.** The prompt wording is our own, not theirs, and training here keeps their reported hyperparameters but not their data. An adapter trained by another team may behave differently under our prompt. Their reported leaderboard score (0.866 average MRA) is theirs; nothing here reproduces it.

The code uses the documented ComTrackB recipe as a reference. It is an independent learning implementation and has not been compared against the participant's outputs. Base-model inference and one LoRA training (run `20261211-201417`) have been run; see the README. The base checkpoint, adapter, videos, and training labels are not included.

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

The CSV needs an identifier in its first column, plus `video_id`, `fps` and `question`. The question must state one supported unit; some published validation questions do not, so add a `unit` column for those rows. The output keeps the template columns and fills `parsed_value` (blank when the answer was invalid); raw responses go to a `.journal.jsonl` file beside it, which also lets an interrupted run resume. For validation data with label columns add `--validation-data`. Videos default to `<video_id>.mp4` under `--video-dir`; provide a `video` or `video_path` column to select another relative path. Inputs containing non-empty ground-truth columns are rejected unless `--validation-data` is given.

## Training

Training input is a JSON list of rows with unique `item_id`, `video_path`, `question`, and `answer`. Use only the training split. If `answer` contains teacher-generated pseudo-labels, record that fact and do not describe them as ground truth.

```bash
quantiphy-train --base-model path/to/vision-language-model \
  --training-json path/to/training-rows.json \
  --output-dir data/06_models/lora-adapter
```

The hyperparameter record in `trackb_plan.py` summarizes the published method settings. Training rows are checked with the same answer contract as inference. The training module defaults to that recorded recipe; it does not recreate the original team's prepared data or weights.

## Scoring and limits

Use the `evaluation` Kedro pipeline only with a validation split containing `parsed_value`, `ground_truth_posterior`, and category labels. The hidden test labels must never be used for tuning. For leaderboard submission, match the official template and use the [official evaluator](https://github.com/PaulineLi/QuantiPhy/blob/main/evaluator.py).

Invalid, blank or zero predictions count as 0 in the category means, as in the official evaluator (an earlier version of `mra.py` dropped them and overstated MRA). To score local predictions on validation data (158 rows, from `PaulineLi/QuantiPhy-validation`):

```bash
quantiphy-score --predictions-csv path/to/predictions.csv \
  --labels-csv path/to/validation-labels.csv
```

The pipeline is intentionally not described as an exact reproduction: model-specific video processing may need adjustment for the chosen checkpoint, and inference (base model and our LoRA, validation set) and one LoRA training have been run. The ComTrackB repository is linked as the published source of the high-level recipe; its code and artifacts are not included.

## Running validation inference on Kaggle

`kaggle/run_validation.py` is a script for a Kaggle notebook with GPU and Internet on. It installs the pinned video dependencies, downloads `PaulineLi/QuantiPhy-validation`, runs the base model without an adapter, and scores it. A free T4 has no native bf16, so `--dtype auto` picks fp16 there; fp16 can overflow on a bf16-trained model, so inspect `status` values in the journal. Unit-less validation questions that mention a diameter are given metres; other unit-less rows are dropped and printed. With `kaggle kernels push -p kaggle` the metadata file is used as is.
