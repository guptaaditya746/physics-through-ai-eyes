"""Single-item video inference path for a supplied vision-language model and LoRA adapter.

The implementation follows the general recipe described in ComTrackB but is written
independently. Large model weights and benchmark videos are not bundled.
"""
from pathlib import Path

SYSTEM_PROMPT = (
    "You are an expert video analyst specializing in physics measurements. "
    "Estimate the requested quantity from the video. Return only one number followed "
    "by the requested unit, for example: 2.5 m. Do not include an explanation."
)


def load_model(base_model, adapter_path, device="cuda"):
    """Load a local vision-language checkpoint and an optional PEFT adapter."""
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor
    except ImportError as error:
        raise ImportError(
            "Install the optional video dependencies listed in pyproject.toml"
        ) from error

    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(
        str(base_model),
        trust_remote_code=True,
        dtype=dtype,
        attn_implementation="sdpa",
    ).to(device)
    processor = AutoProcessor.from_pretrained(
        str(base_model),
        trust_remote_code=True,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    return model, processor


def _video_payload(video_path, *, fps=2.0, frame_count=32, max_pixels=262144):
    """Decode a bounded set of frames with the upstream Qwen video utility."""
    try:
        from qwen_vl_utils.vision_process import fetch_video
    except ImportError as error:
        raise ImportError("Install qwen-vl-utils to decode video inputs") from error
    source = str(Path(video_path).expanduser().resolve())
    request = {
        "video": source,
        "min_pixels": 0,
        "max_pixels": int(max_pixels),
        "video_fps": float(fps),
        "nframes": int(frame_count),
    }
    try:
        video, sampled_fps, metadata = fetch_video(
            request,
            return_video_sample_fps=True,
            return_video_metadata=True,
        )
    except ValueError as error:
        match = __import__("re").search(
            r"nframes should in interval \\[(\\d+), (\\d+)\\], but got (\\d+)",
            str(error),
        )
        if match is None:
            raise
        minimum, maximum, requested = map(int, match.groups())
        if requested <= maximum or maximum < minimum:
            raise
        request["nframes"] = maximum
        video, sampled_fps, metadata = fetch_video(
            request,
            return_video_sample_fps=True,
            return_video_metadata=True,
        )
    return video, float(sampled_fps), dict(metadata or {})


def _generate_once(model, processor, video_path, question, *, max_new_tokens=64):
    import torch

    video, sampled_fps, metadata = _video_payload(video_path)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "video"},
                {"type": "text", "text": question},
            ],
        },
    ]
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = processor(
        text=[text],
        videos=[video],
        return_tensors="pt",
        videos_kwargs={
            "return_metadata": True,
            "do_sample_frames": False,
            "video_metadata": {
                **metadata,
                "fps": sampled_fps,
            },
        },
    )
    device = next(model.parameters()).device
    inputs = {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in inputs.items()
    }
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=int(max_new_tokens),
            return_dict_in_generate=True,
        )
    prompt_length = inputs["input_ids"].shape[1]
    continuation = generated.sequences[:, prompt_length:]
    token_ids = continuation[0].tolist()
    eos_id = processor.tokenizer.eos_token_id
    ended_with_eos = eos_id is not None and eos_id in token_ids
    raw = processor.batch_decode(
        continuation,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()
    return {
        "raw": raw,
        "new_tokens": len(token_ids),
        "ended_with_eos": ended_with_eos,
    }


def predict_one(record, model, processor, *, max_new_tokens=64, retry=True):
    """Predict and validate one row. The model sees only this row's video and question."""
    from .answer_contract import parse_answer

    video_path = record.get("video_path")
    question = str(record.get("question", "")).strip()
    expected_unit = record.get("expected_unit")
    if not video_path or not question or not expected_unit:
        raise ValueError("Each row needs video_path, question, and expected_unit")

    attempts = []
    public_fields = {
        key: value for key, value in record.items()
        if key not in {"item_id", "video_path", "expected_unit", "allow_negative", "category"}
    }
    prompts = [question]
    if retry:
        prompts.append(
            question
            + "\nReturn exactly one finite number followed by "
            + str(expected_unit)
            + ". Do not add any other text."
        )
    for prompt in prompts:
        generation = _generate_once(
            model,
            processor,
            video_path,
            prompt,
            max_new_tokens=max_new_tokens,
        )
        raw = generation["raw"]
        attempts.append(raw)
        try:
            if generation["new_tokens"] >= int(max_new_tokens):
                raise ValueError("Generation reached the token limit")
            if not generation["ended_with_eos"]:
                raise ValueError("Generation did not stop with the model's EOS token")
            parsed = parse_answer(
                raw,
                expected_unit,
                allow_negative=record.get("allow_negative", True),
            )
            return {
                **public_fields,
                "item_id": record.get("item_id"),
                "raw_response": raw,
                "parsed_value": parsed["value"],
                "unit": parsed["unit"],
                "attempts": len(attempts),
                "status": "accepted",
            }
        except ValueError:
            continue
    return {
        **public_fields,
        "item_id": record.get("item_id"),
        "raw_response": attempts[-1] if attempts else "",
        "parsed_value": None,
        "unit": None,
        "attempts": len(attempts),
        "status": "invalid answer; leave prediction blank",
    }


def predict_rows(records, model, processor):
    """Run rows independently and retain input order."""
    rows = list(records)
    seen = set()
    outputs = []
    for row in rows:
        item_id = row.get("item_id")
        if item_id is None or str(item_id) in seen:
            raise ValueError("Every row needs a unique item_id")
        seen.add(str(item_id))
        outputs.append(predict_one(row, model, processor))
    return outputs
