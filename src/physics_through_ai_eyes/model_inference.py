"""Single-item video inference for a vision-language model with an optional LoRA adapter.

The recipe follows what the ComTrackB report describes (greedy decoding, 32 frames at
2 fps, thinking disabled, whole-answer validation, at most one retry) but the code is
written independently. Model weights and benchmark videos are not bundled.
The base-model path (no adapter) has been run on the public validation set; adapter
loading has not been exercised.
"""
import json
from pathlib import Path

from .prompting import clarification, record_context, render_prompt
from .trackb_plan import BASE_MODEL_ID, BASE_MODEL_REVISION, INFERENCE
from .video_input import load_video

MAX_CONTEXT_TOKENS = 16384


def _revision_for(base_model):
    """Pin the published revision only when the public repository id is used."""
    return BASE_MODEL_REVISION if str(base_model) == BASE_MODEL_ID else None


def pick_dtype(torch, device, requested="auto"):
    """bf16 on GPUs that support it natively (compute capability 8+), else fp16; fp32 on CPU.

    fp16 can overflow on a model trained in bf16, so check outputs from fp16 runs.
    """
    names = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    if requested != "auto":
        return names[requested]
    if not str(device).startswith("cuda"):
        return torch.float32
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def load_model(base_model, adapter_path, device="cuda", dtype="auto"):
    """Load a vision-language checkpoint and an optional PEFT adapter."""
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor
    except ImportError as error:
        raise ImportError(
            "Install the optional video dependencies listed in pyproject.toml"
        ) from error

    torch.manual_seed(1)
    dtype = pick_dtype(torch, device, dtype)
    revision = _revision_for(base_model)
    model = AutoModelForImageTextToText.from_pretrained(
        str(base_model),
        revision=revision,
        trust_remote_code=True,
        dtype=dtype,
        attn_implementation="sdpa",
    ).to(device)
    processor = AutoProcessor.from_pretrained(
        str(base_model), revision=revision, trust_remote_code=True
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    model.config.use_cache = True
    return model, processor


def _eos_ids(model, processor):
    eos = getattr(model.generation_config, "eos_token_id", None)
    ids = [eos] if isinstance(eos, int) else list(eos or [])
    if not ids and processor.tokenizer.eos_token_id is not None:
        ids = [processor.tokenizer.eos_token_id]
    return ids


def _trim_generation(token_ids, eos_ids, pad_id=None):
    """Length and stop status of one generated sequence.

    Sequences in a batch are padded to the longest one, so cut at the first EOS token;
    without an EOS, drop trailing padding and report that the model did not stop.
    """
    for index, token in enumerate(token_ids):
        if token in eos_ids:
            return {"new_tokens": index + 1, "ended_with_eos": True}
    row = list(token_ids)
    while row and pad_id is not None and row[-1] == pad_id:
        row.pop()
    return {"new_tokens": len(row), "ended_with_eos": False}


def _generate_once(model, processor, clip, question, *, extra="", max_new_tokens=64, context="",
                   samples=1, temperature=0.7, top_p=0.9):
    import torch

    prompt = render_prompt(processor, question, extra, context)
    inputs = processor(
        text=[prompt],
        videos=[clip["frames"]],
        return_tensors="pt",
        videos_kwargs={
            "return_metadata": True,
            "do_sample_frames": False,
            "video_metadata": clip["metadata"],
        },
    )
    parameter = next(model.parameters())
    inputs = {
        key: (value.to(device=parameter.device,
                       dtype=parameter.dtype if key == "pixel_values_videos" else value.dtype)
              if isinstance(value, torch.Tensor) else value)
        for key, value in inputs.items()
    }
    prompt_length = int(inputs["input_ids"].shape[1])
    if prompt_length + int(max_new_tokens) > MAX_CONTEXT_TOKENS:
        raise ValueError(f"Prompt is too long for this recipe: {prompt_length} tokens")
    sampling = {"do_sample": False}
    if int(samples) > 1:
        sampling = {"do_sample": True, "temperature": float(temperature), "top_p": float(top_p),
                    "num_return_sequences": int(samples)}
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=int(max_new_tokens),
            use_cache=True,
            **sampling,
        )
    eos_ids = set(_eos_ids(model, processor))
    pad_id = getattr(processor.tokenizer, "pad_token_id", None)
    pad_id = None if pad_id in eos_ids else pad_id
    texts = processor.batch_decode(
        output[:, prompt_length:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    results = []
    for row, text in zip(output[:, prompt_length:].tolist(), texts):
        results.append({"raw": text.strip(), **_trim_generation(row, eos_ids, pad_id)})
    return results[0] if int(samples) <= 1 else results


def predict_one(record, model, processor, *, max_new_tokens=64, retry=True, require_unit=True,
                frames=None, max_pixels=None, with_context=False):
    """Predict and validate one row. The model sees only this row's video and question.

    `frames` and `max_pixels` default to the recipe values in `trackb_plan.INFERENCE`.
    `with_context=True` puts the row's prior and depth info in front of the question
    (see `prompting.context_prefix`); off by default so earlier runs stay reproducible.
    """
    from .answer_contract import parse_answer

    video_path = record.get("video_path")
    question = str(record.get("question", "")).strip()
    expected_unit = record.get("expected_unit")
    if not video_path or not question or not expected_unit:
        raise ValueError("Each row needs video_path, question, and expected_unit")

    hidden = {"video_path", "expected_unit", "allow_negative", "category"}
    public_fields = {key: value for key, value in record.items() if key not in hidden}
    clip = load_video(
        video_path,
        frame_count=int(frames or INFERENCE["frames"]),
        max_pixels=int(max_pixels or INFERENCE["max_pixels"]),
        native_fps=record.get("fps"),
    )
    context = record_context(record) if with_context else ""
    extras = [""]
    if retry:
        extras.append(clarification(expected_unit))

    attempts = []
    for extra in extras:
        generation = _generate_once(
            model, processor, clip, question, extra=extra, max_new_tokens=max_new_tokens,
            context=context,
        )
        attempts.append(generation["raw"])
        try:
            if generation["new_tokens"] >= int(max_new_tokens):
                raise ValueError("Generation reached the token limit")
            if not generation["ended_with_eos"]:
                raise ValueError("Generation did not stop with the model's EOS token")
            parsed = parse_answer(
                generation["raw"],
                expected_unit,
                allow_negative=record.get("allow_negative", True),
                require_unit=require_unit,
            )
            return {
                **public_fields,
                "raw_response": generation["raw"],
                "parsed_value": parsed["value"],
                "unit": parsed["unit"],
                "attempts": len(attempts),
                "status": "accepted",
            }
        except ValueError:
            continue
    return {
        **public_fields,
        "raw_response": attempts[-1] if attempts else "",
        "parsed_value": None,
        "unit": None,
        "attempts": len(attempts),
        "status": "invalid answer; leave prediction blank",
    }


def median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else 0.5 * (ordered[middle - 1] + ordered[middle])


def predict_one_sampled(record, model, processor, *, samples=5, temperature=0.7, top_p=0.9,
                        max_new_tokens=64, require_unit=True, frames=None, max_pixels=None,
                        with_context=False):
    """Draw `samples` answers in one generate call; the prediction is the median of the valid ones.

    Every sample and its parse result are kept (`sample_values`, `sample_raw`) so other
    aggregations (first sample, mean, log-space median) can be scored later without a GPU.
    """
    from .answer_contract import parse_answer

    video_path = record.get("video_path")
    question = str(record.get("question", "")).strip()
    expected_unit = record.get("expected_unit")
    if not video_path or not question or not expected_unit:
        raise ValueError("Each row needs video_path, question, and expected_unit")
    hidden = {"video_path", "expected_unit", "allow_negative", "category"}
    public_fields = {key: value for key, value in record.items() if key not in hidden}
    clip = load_video(video_path, frame_count=int(frames or INFERENCE["frames"]),
                      max_pixels=int(max_pixels or INFERENCE["max_pixels"]), native_fps=record.get("fps"))
    context = record_context(record) if with_context else ""
    generations = _generate_once(model, processor, clip, question, max_new_tokens=max_new_tokens,
                                 context=context, samples=samples, temperature=temperature, top_p=top_p)
    values = []
    for generation in generations:
        try:
            if generation["new_tokens"] >= int(max_new_tokens) or not generation["ended_with_eos"]:
                raise ValueError("incomplete generation")
            parsed = parse_answer(generation["raw"], expected_unit,
                                  allow_negative=record.get("allow_negative", True), require_unit=require_unit)
            values.append(parsed["value"])
        except ValueError:
            values.append(None)
    valid = [v for v in values if v is not None]
    return {
        **public_fields,
        "raw_response": generations[0]["raw"] if generations else "",
        "sample_raw": [g["raw"] for g in generations],
        "sample_values": values,
        "parsed_value": median(valid) if valid else None,
        "unit": expected_unit if valid else None,
        "attempts": 1,
        "status": "accepted" if valid else "invalid answer; leave prediction blank",
    }


def predict_rows(records, model, processor, journal_path=None, progress_every=10,
                 require_unit=True, frames=None, max_pixels=None, with_context=False, samples=1):
    """Run rows independently, keeping input order.

    With `journal_path`, each finished row is appended to a JSON-lines file and rows
    already in that file are skipped, so an interrupted run can be resumed. Resuming
    assumes the same model, adapter, and settings as the interrupted run.
    """
    rows = list(records)
    seen = set()
    for row in rows:
        item_id = row.get("item_id")
        if item_id is None or str(item_id) in seen:
            raise ValueError("Every row needs a unique item_id")
        seen.add(str(item_id))

    done = {}
    journal = Path(journal_path) if journal_path else None
    if journal and journal.exists():
        for line in journal.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                done[str(entry["item_id"])] = entry
    elif journal:
        journal.parent.mkdir(parents=True, exist_ok=True)

    outputs = []
    for index, row in enumerate(rows, start=1):
        key = str(row["item_id"])
        if key not in done:
            try:
                if int(samples) > 1:
                    done[key] = predict_one_sampled(row, model, processor, samples=samples,
                                                    require_unit=require_unit, frames=frames,
                                                    max_pixels=max_pixels, with_context=with_context)
                else:
                    done[key] = predict_one(row, model, processor, require_unit=require_unit,
                                            frames=frames, max_pixels=max_pixels,
                                            with_context=with_context)
            except Exception as error:  # one bad video must not end a long run
                hidden = {"video_path", "expected_unit", "allow_negative", "category"}
                done[key] = {
                    **{k: v for k, v in row.items() if k not in hidden},
                    "raw_response": "",
                    "parsed_value": None,
                    "unit": None,
                    "attempts": 0,
                    "status": f"error: {type(error).__name__}: {error}",
                }
            if journal:
                with journal.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(done[key], ensure_ascii=False) + "\n")
        outputs.append(done[key])
        if progress_every and index % progress_every == 0:
            print(f"{index}/{len(rows)} rows", flush=True)
    return outputs
