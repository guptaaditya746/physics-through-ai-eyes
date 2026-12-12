"""Decode a bounded number of frames plus the timing metadata the processor needs.

`qwen_vl_utils.vision_process.fetch_video` returns `((video, metadata), sample_fps)`
when both `return_video_metadata` and `return_video_sample_fps` are set (checked
against qwen-vl-utils 0.0.14). The video is a float tensor shaped (T, C, H, W).

Frame timestamps are derived from `frames_indices / fps`, so `fps` in the metadata
must be the video's *native* frame rate, not the rate at which frames were sampled.
The benchmark CSV provides it in its `fps` column.
"""
import os
from pathlib import Path

_KEPT_METADATA = ("total_num_frames", "fps", "width", "height", "duration",
                  "video_backend", "frames_indices")


def _positive(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 and number == number and number != float("inf") else None


def reorder_frames(frames, order=""):
    """R6 physics_shuffle intervention: "shuffle" permutes the sampled frames with a fixed seed
    (746) while the metadata timestamps stay increasing, so temporal order is destroyed but every
    frame is still shown; "reverse" plays them backwards; "" leaves them alone."""
    if not order:
        return frames
    if order == "reverse":
        return frames[::-1].copy()
    if order == "shuffle":
        import numpy as np

        return frames[np.random.default_rng(746).permutation(len(frames))]
    raise ValueError(f"unknown QUANTIPHY_FRAME_ORDER {order!r}")


def load_video(video_path, *, frame_count=32, max_pixels=262144, native_fps=None):
    """Return {"frames": uint8 (T,H,W,C) array, "metadata": dict, "sampled_fps": float}."""
    os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", "decord")
    try:
        from decord import VideoReader, cpu
        from qwen_vl_utils.vision_process import fetch_video
    except ImportError as error:
        raise ImportError("Install the optional video dependencies listed in pyproject.toml") from error

    source = Path(video_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Video not found: {source}")
    total = len(VideoReader(str(source), ctx=cpu(0)))
    # The decoder needs an even frame count that does not exceed the clip length.
    frames_wanted = min(int(frame_count), total // 2 * 2)
    if frames_wanted < 2:
        raise ValueError(f"Video has too few frames to sample: {source}")

    (video, raw_metadata), sampled_fps = fetch_video(
        {
            "video": str(source),
            "min_pixels": 0,
            "max_pixels": int(max_pixels),
            "nframes": frames_wanted,
        },
        return_video_sample_fps=True,
        return_video_metadata=True,
    )
    count = int(video.shape[0])
    metadata = {k: v for k, v in dict(raw_metadata or {}).items() if k in _KEPT_METADATA}
    indices = metadata.get("frames_indices")
    if hasattr(indices, "tolist"):
        indices = indices.tolist()
    if not indices or len(indices) != count:
        indices = list(range(count))
    metadata["frames_indices"] = list(indices)
    metadata["total_num_frames"] = int(metadata.get("total_num_frames", total))
    metadata["fps"] = _positive(native_fps) or _positive(metadata.get("fps")) or float(sampled_fps)

    frames = video.clamp(0, 255).permute(0, 2, 3, 1).cpu().numpy().astype("uint8")
    frames = reorder_frames(frames, os.environ.get("QUANTIPHY_FRAME_ORDER", ""))
    return {"frames": frames, "metadata": metadata, "sampled_fps": float(sampled_fps)}
