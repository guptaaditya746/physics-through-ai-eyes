"""Small-batch answer-only LoRA fine-tuning workflow for video question rows.

Expected JSON input: a list of rows with video_path, question, and answer. Use
training-split labels only. Pseudo-labels must be identified as pseudo-labels in
reports and must never be treated as benchmark ground truth.
"""
import json
import random
from pathlib import Path

from .answer_contract import parse_answer, quantity_allows_negative, requested_unit
from .prompting import record_context, render_prompt
from .trackb_plan import BASE_MODEL_ID, BASE_MODEL_REVISION, LORA, TRAINING, TRAINING_VIDEO
from .video_input import load_video


def validate_training_row(row):
    """Check one row against the same answer contract used at inference time.

    The answer must be one number in the unit the question asks for, so the model is
    trained on exactly the output format that inference will accept.
    """
    for key in ("video_path", "question", "answer"):
        if not str(row.get(key, "")).strip():
            raise ValueError(f"Training rows need a non-empty {key}")
    question = str(row["question"]).strip()
    parse_answer(
        str(row["answer"]).strip(),
        requested_unit(question),
        allow_negative=quantity_allows_negative(question),
    )


def _encode_target_row(row, processor, with_context=False):
    import torch

    validate_training_row(row)
    question = str(row["question"]).strip()
    answer = str(row["answer"]).strip()
    clip = load_video(
        row["video_path"],
        frame_count=TRAINING_VIDEO["frames"],
        max_pixels=TRAINING_VIDEO["max_pixels"],
        native_fps=row.get("fps"),
    )
    prompt = render_prompt(processor, question, context=record_context(row) if with_context else "")
    marker = "<|im_start|>"
    marker_ids = processor.tokenizer.encode(marker, add_special_tokens=False)
    if len(marker_ids) != 1:
        raise ValueError("Tokenizer does not encode the answer-boundary marker as one token")
    # The marker is a temporary sentinel that locates where the answer starts; it is
    # removed again below so the answer follows the prompt directly.
    full_text = prompt + marker + answer + "<|im_end|>"
    inputs = processor(
        text=[full_text],
        videos=[clip["frames"]],
        return_tensors="pt",
        videos_kwargs={
            "return_metadata": True,
            "do_sample_frames": False,
            "video_metadata": clip["metadata"],
        },
    )
    ids = inputs["input_ids"][0]
    matches = (ids == marker_ids[0]).nonzero(as_tuple=True)[0]
    if len(matches) == 0:
        raise ValueError("Could not locate answer boundary in the encoded sequence")
    boundary = int(matches[-1].item())
    for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
        if key in inputs:
            inputs[key] = torch.cat((inputs[key][:, :boundary],
                                     inputs[key][:, boundary + 1:]), dim=1)
    ids = inputs["input_ids"][0]
    labels = torch.full_like(ids, -100)
    labels[boundary:] = ids[boundary:]
    if not torch.any(labels[boundary:] != -100):
        raise ValueError("No answer tokens remain after the boundary")
    inputs["labels"] = labels.unsqueeze(0)
    return inputs


def planned_optimizer_steps(rows, accumulation, epochs, max_steps=None):
    """Optimizer steps the loop will take: ceil(rows / accumulation) per epoch, capped."""
    if rows < 1 or accumulation < 1 or epochs < 1:
        raise ValueError("rows, gradient_accumulation_steps and epochs must be positive")
    total = (rows + accumulation - 1) // accumulation * epochs
    return min(total, int(max_steps)) if max_steps else total


def loss_summary(losses, window=5):
    """First-window and last-window mean loss, and whether every loss was finite."""
    finite = [x for x in losses if x == x and abs(x) != float("inf")]
    if not losses:
        return {"steps": 0, "all_finite": False}
    k = max(1, min(window, len(losses) // 2 or 1))
    first = sum(losses[:k]) / k
    last = sum(losses[-k:]) / k
    return {"steps": len(losses), "all_finite": len(finite) == len(losses),
            "first_mean": first, "last_mean": last, "change": last - first}


def train_lora(
    base_model,
    train_json,
    output_dir,
    *,
    initial_adapter=None,
    learning_rate=None,
    epochs=None,
    gradient_accumulation_steps=None,
    max_steps=None,
    with_context=False,
    log_every=5,
    max_bad_fraction=0.05,
):
    """Fine-tune a LoRA adapter on answer-only targets and save adapter files.

    `max_steps` stops after that many optimizer steps (for a smoke test); the learning-rate
    schedule is built for the capped length. A row whose video cannot be decoded is
    skipped and counted; more than `max_bad_fraction` of rows failing aborts the run.
    Writes `training_history.json` (loss per optimizer step) next to the adapter.
    """
    try:
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import (
            AutoModelForImageTextToText,
            AutoProcessor,
            get_linear_schedule_with_warmup,
        )
    except ImportError as error:
        raise ImportError("Install the optional video training dependencies first") from error
    import time

    path = Path(train_json)
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Training JSON must contain a non-empty list of rows")
    if len({str(row.get("item_id", i)) for i, row in enumerate(rows)}) != len(rows):
        raise ValueError("Training item_id values must be unique")

    for row in rows:
        validate_training_row(row)  # fail before loading a large model

    seed = int(TRAINING["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        device, dtype = "cuda", torch.bfloat16
    else:
        device, dtype = "cpu", torch.float32

    revision = BASE_MODEL_REVISION if str(base_model) == BASE_MODEL_ID else None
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
    if initial_adapter:
        model = PeftModel.from_pretrained(
            model, str(initial_adapter), is_trainable=True
        )
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                r=LORA["rank"],
                lora_alpha=LORA["alpha"],
                lora_dropout=LORA["dropout"],
                bias=LORA["bias"],
                target_modules=list(LORA["target_modules"]),
                task_type="CAUSAL_LM",
            ),
        )
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("No trainable adapter parameters were created")
    if any("lora_" not in name for name, parameter in model.named_parameters()
           if parameter.requires_grad):
        raise ValueError("Only LoRA parameters may be trainable in this recipe")
    trainable_count = sum(parameter.numel() for parameter in trainable)
    # lora_B starts at zero; after real updates its norm must be > 0.
    lora_b = [parameter for name, parameter in model.named_parameters()
              if parameter.requires_grad and "lora_B" in name]
    lora_b_norm_start = float(sum(parameter.detach().float().norm() ** 2 for parameter in lora_b) ** 0.5)

    accumulation = int(
        gradient_accumulation_steps or TRAINING["gradient_accumulation_steps"]
    )
    epoch_count = int(epochs or TRAINING["epochs"])
    total_steps = planned_optimizer_steps(len(rows), accumulation, epoch_count, max_steps)
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(learning_rate or TRAINING["learning_rate"]),
        weight_decay=0.0,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(total_steps * 0.03)),
        num_training_steps=total_steps,
    )
    print(f"\033[1;36m▶ training\033[0m rows={len(rows)} epochs={epoch_count} accumulation={accumulation} "
          f"optimizer_steps={total_steps} lr={optimizer.param_groups[0]['lr']:g} "
          f"trainable={trainable_count:,} context={'prior+depth' if with_context else 'question only'}",
          flush=True)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    optimizer_steps = 0
    history, bad_rows = [], []
    window_loss, window_rows = 0.0, 0
    started = time.time()
    done = False
    for epoch_index in range(epoch_count):
        order = list(range(len(rows)))
        random.Random(seed + epoch_index).shuffle(order)
        remainder = len(order) % accumulation
        for position, row_index in enumerate(order):
            group_size = remainder if remainder and position >= len(order) - remainder else accumulation
            try:
                encoded = _encode_target_row(rows[row_index], processor, with_context=with_context)
            except Exception as error:  # an unreadable video must not end a multi-hour run
                bad_rows.append({"item_id": rows[row_index].get("item_id"), "error": f"{type(error).__name__}: {error}"})
                print(f"\033[33m  ⚠ skipped {rows[row_index].get('item_id')}: {type(error).__name__}: {error}\033[0m", flush=True)
                if len(bad_rows) > max(3, max_bad_fraction * len(rows)):
                    raise RuntimeError(f"{len(bad_rows)} rows failed to encode; aborting") from error
                encoded = None
            if encoded is not None:
                encoded = {
                    key: (value.to(device=device, dtype=dtype if key == "pixel_values_videos" else value.dtype)
                          if isinstance(value, torch.Tensor) else value)
                    for key, value in encoded.items()
                }
                loss = model(**encoded).loss
                (loss / group_size).backward()
                window_loss += float(loss.detach())
                window_rows += 1
            is_update = (position + 1) % accumulation == 0 or position == len(order) - 1
            if is_update and window_rows:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
                history.append({"step": optimizer_steps, "epoch": epoch_index + 1,
                                "loss": window_loss / window_rows, "grad_norm": grad_norm,
                                "lr": scheduler.get_last_lr()[0], "seconds": round(time.time() - started, 1)})
                window_loss, window_rows = 0.0, 0
                if log_every and (optimizer_steps % log_every == 0 or optimizer_steps in (1, total_steps)):
                    h = history[-1]
                    rate = h["seconds"] / optimizer_steps
                    eta = rate * (total_steps - optimizer_steps) / 60
                    print(f"  step {optimizer_steps:5d}/{total_steps}  loss {h['loss']:.4f}  grad {grad_norm:7.3f}  "
                          f"lr {h['lr']:.2e}  {rate:5.1f}s/step  eta {eta:6.1f} min", flush=True)
                if max_steps and optimizer_steps >= int(max_steps):
                    done = True
                    break
        if done:
            break

    lora_b_norm_end = float(sum(parameter.detach().float().norm() ** 2 for parameter in lora_b) ** 0.5)
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(target)
    processor.save_pretrained(target)
    summary = loss_summary([h["loss"] for h in history])
    result = {
        "adapter_dir": str(target),
        "training_rows": len(rows),
        "skipped_rows": len(bad_rows),
        "epochs": epoch_count,
        "optimizer_steps": optimizer_steps,
        "max_steps": max_steps,
        "seed": seed,
        "with_context": bool(with_context),
        "seconds": round(time.time() - started, 1),
        "loss": summary,
        "lora_b_norm_start": lora_b_norm_start,
        "lora_b_norm_end": lora_b_norm_end,
        "adapter_changed": lora_b_norm_end > lora_b_norm_start + 1e-8,
        "supervision": "answer-only; labels are pseudo-labels unless the JSON says otherwise",
    }
    (target / "training_history.json").write_text(
        json.dumps({"result": result, "history": history, "skipped": bad_rows}, indent=1), encoding="utf-8")
    return result
