"""CPU dry-run fakes for the cluster driver. NOTHING produced here is a model result.

`cluster/dry_run.sh` runs every stage of `cluster/run_all.sh` on a laptop-class CPU. The
QuantiPhy stages need Qwen-VL (about 16 GB of weights and a GPU), so with
`QUANTIPHY_FAKE_VLM=1` the inference and training command lines swap the model for a FAKE:

* inference: every row still goes through the real CSV loading, unit contract, answer parser,
  journal, prediction CSV and scorer; the frames are still decoded (decord only) so missing or
  broken videos fail as they would on the node. The "answer" is the row's own label times
  log-normal noise (seeded by config and row), about 4% of rows answer with text that cannot be
  parsed, and sampled mode returns five noisy draws, one of which may be invalid. Raw responses
  start with `FAKE` so a fake journal can never be mistaken for a real one.
* training: writes a `training_history.json` with the real schema, a placeholder adapter file
  whose content says FAKE, and a `FAKE_ADAPTER` marker.

The fixture builder (`python -m physics_through_ai_eyes.dry_run fixtures ...`) makes tiny videos
for a validation CSV (downloaded at run time, never committed) and a small measurement-db-shaped
parquet tree with random binary responses for the score replay.
"""
import argparse
import contextvars
import csv
import hashlib
import json
import math
import os
import random
from pathlib import Path

FAKE_TAG = "FAKE dry-run answer, not a model output"
_CURRENT = contextvars.ContextVar("dry_run_record", default=None)
LABEL_COLUMNS = ("ground_truth_posterior", "answer", "ground_truth", "gt")


def enabled():
    return os.environ.get("QUANTIPHY_FAKE_VLM", "") not in ("", "0")


def _rng(*parts):
    seed = int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)
    return random.Random(seed)


def read_labels(csv_path):
    """{item_id: float label or None} from the first column and the first label column."""
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        id_column = reader.fieldnames[0]
        label = next((c for c in reader.fieldnames if c and c.casefold() in LABEL_COLUMNS), None)
        out = {}
        for index, row in enumerate(reader):
            item = (row.get(id_column) or "").strip() or str(index)
            try:
                out[item] = float(row[label]) if label else None
            except (TypeError, ValueError):
                out[item] = None
    return out


def fake_answer(truth, unit, key, bias=-0.15, sigma=0.5, invalid=0.04):
    """One fake raw response: label x lognormal noise, or unparseable text."""
    rng = _rng(key)
    if truth is None or rng.random() < invalid:
        return f"{FAKE_TAG}: cannot tell"
    value = abs(truth) * math.exp(rng.gauss(bias, sigma))
    return f"{value:.4g} {unit}"


def _decode_only(video_path, *, frame_count=32, max_pixels=262144, native_fps=None):
    """Frame decoding without qwen-vl-utils: proves the file exists and has enough frames."""
    from decord import VideoReader, cpu

    source = Path(video_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Video not found: {source}")
    reader = VideoReader(str(source), ctx=cpu(0))
    wanted = min(int(frame_count), len(reader) // 2 * 2)
    if wanted < 2:
        raise ValueError(f"Video has too few frames to sample: {source}")
    step = len(reader) / wanted
    frames = reader.get_batch([int(i * step) for i in range(wanted)]).asnumpy()
    from .video_input import reorder_frames

    frames = reorder_frames(frames, os.environ.get("QUANTIPHY_FRAME_ORDER", ""))
    return {"frames": frames, "metadata": {"fps": float(native_fps or reader.get_avg_fps())},
            "sampled_fps": float(native_fps or reader.get_avg_fps())}


def install_fake_inference(questions_csv, config_key):
    """Patch model_inference so predict_rows runs without a model. Returns the patched module."""
    from . import model_inference as mi

    labels = read_labels(questions_csv)
    real_one, real_sampled = mi.predict_one, mi.predict_one_sampled

    def fake_generate(model, processor, clip, question, *, extra="", max_new_tokens=64, context="",
                      samples=1, temperature=0.7, top_p=0.9):
        record = _CURRENT.get()
        truth = labels.get(str(record["item_id"]))
        unit = record["expected_unit"]
        attempt = "retry" if extra else "first"
        if int(samples) <= 1:
            raw = fake_answer(truth, unit, (config_key, record["item_id"], attempt))
            return {"raw": raw, "new_tokens": 6, "ended_with_eos": True}
        return [{"raw": fake_answer(truth, unit, (config_key, record["item_id"], s), sigma=0.6, invalid=0.08),
                 "new_tokens": 6, "ended_with_eos": True} for s in range(int(samples))]

    def wrap(real):
        def inner(record, *args, **kwargs):
            token = _CURRENT.set(record)
            try:
                return real(record, *args, **kwargs)
            finally:
                _CURRENT.reset(token)
        return inner

    mi._generate_once = fake_generate
    mi.load_video = _decode_only
    mi.predict_one = wrap(real_one)
    mi.predict_one_sampled = wrap(real_sampled)
    mi.load_model = lambda *a, **k: (None, None)
    return mi


def fake_training(output_dir, max_steps=None, rows=0):
    """Training result in the real schema (see training.train_lora); the adapter is a placeholder."""
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    steps = int(max_steps or max(1, rows // 8) or 1)
    rng = _rng("train", target.name, steps)
    history = [{"step": s + 1, "epoch": 1, "loss": 2.0 * math.exp(-s / max(steps, 1)) + 0.05 * rng.random(),
                "lr": 1e-4} for s in range(steps)]
    losses = [h["loss"] for h in history]
    window = max(1, len(losses) // 5)
    first, last = sum(losses[:window]) / window, sum(losses[-window:]) / window
    result = {"fake": True, "optimizer_steps": steps, "seconds": 0.0, "skipped_rows": 0,
              "loss": {"all_finite": True, "first_mean": first, "last_mean": last, "change": last - first},
              "adapter_changed": True, "rows": rows}
    (target / "training_history.json").write_text(
        json.dumps({"result": result, "history": history, "skipped": []}, indent=1), encoding="utf-8")
    (target / "adapter_model.safetensors").write_bytes(b"FAKE dry-run adapter, not weights\n")
    (target / "FAKE_ADAPTER").write_text("dry run\n")
    return result


# ---------------------------------------------------------------- fixtures
def tiny_videos(csv_path, video_dir, frames=12, size=32):
    """One small decodable mp4 per distinct video_id (exact name kept, leading spaces too)."""
    import imageio.v2 as imageio
    import numpy as np

    video_dir = Path(video_dir)
    video_dir.mkdir(parents=True, exist_ok=True)
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as handle:
        ids = sorted({row["video_id"] for row in csv.DictReader(handle)})
    for video_id in ids:
        path = video_dir / f"{video_id}.mp4"
        if path.exists():
            continue
        stack = []
        for t in range(frames):
            frame = np.full((size, size, 3), 40, dtype=np.uint8)
            frame[8:16, (2 * t) % (size - 8):(2 * t) % (size - 8) + 8] = 220
            stack.append(frame)
        imageio.mimwrite(path, stack, fps=10, macro_block_size=16)
    return len(ids)


def fake_measurement_db(root, benchmarks=12, subjects=24, items=140, seed=746):
    """`<benchmark>/formatted_tables/responses.parquet` with subject_id, item_id, correct (random Rasch)."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    rng = np.random.default_rng(seed)
    ability = rng.normal(0, 1, subjects)
    for b in range(benchmarks):
        folder = Path(root) / f"fake_bench_{b:02d}" / "formatted_tables"
        folder.mkdir(parents=True, exist_ok=True)
        difficulty = rng.normal(0, 1, items)
        logits = ability[:, None] + rng.normal(0, 0.3) - difficulty[None, :]
        y = (rng.random((subjects, items)) < 1 / (1 + np.exp(-logits))).astype(np.int64)
        s, i = np.meshgrid(np.arange(subjects), np.arange(items), indexing="ij")
        pq.write_table(pa.table({"subject_id": [f"model_{v:02d}" for v in s.ravel()],
                                 "item_id": [f"b{b}_q{v:03d}" for v in i.ravel()],
                                 "correct": y.ravel()}), folder / "responses.parquet")
    return benchmarks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    v = sub.add_parser("videos")
    v.add_argument("--csv", required=True)
    v.add_argument("--video-dir", required=True)
    m = sub.add_parser("measurement-db")
    m.add_argument("--root", required=True)
    m.add_argument("--benchmarks", type=int, default=12)
    args = parser.parse_args(argv)
    if args.command == "videos":
        print(f"FAKE dry-run videos: {tiny_videos(args.csv, args.video_dir)} in {args.video_dir}")
    else:
        print(f"FAKE measurement-db: {fake_measurement_db(args.root, args.benchmarks)} benchmarks in {args.root}")


if __name__ == "__main__":
    main()
