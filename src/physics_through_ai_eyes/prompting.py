"""Prompt construction shared by training and inference.

Training and inference must show the model exactly the same prompt, otherwise the
fine-tuned adapter sees a format at test time it never learned. Both paths therefore
call `render_prompt`. This module needs no model libraries.

The wording is written for this repository. It is not a copy of the ComTrackB
prompts, so an adapter trained by another team may respond slightly differently.
"""

SYSTEM_PROMPT = (
    "You are an expert video analyst specializing in physics measurements. "
    "Estimate the requested quantity from the video. Return only one number followed "
    "by the requested unit, for example: 2.5 m. Do not include an explanation."
)
ANSWER_SUFFIX = "\n\nAnswer with one number and its unit only."

# The base checkpoint's chat template ignores `enable_thinking`, so a closed, empty
# reasoning block has to be added by hand. This is the step ComTrackB documents as
# "thinking disabled, empty think block appended".
_EMPTY_THINK = "<think>\n\n</think>\n\n"


def close_thinking(text):
    """Make a rendered generation prompt end with an empty, closed reasoning block."""
    if text.endswith(_EMPTY_THINK):
        return text
    if text.endswith("<think>\n"):
        return text + "\n</think>\n\n"
    return text + _EMPTY_THINK


def clarification(unit):
    """Extra instruction used for the single retry after an invalid answer."""
    return (
        f"\nReturn exactly one finite number with at most six significant digits "
        f"followed by {unit}. Do not add any other text."
    )


def _present(value):
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"", "nan", "none"} else text


def context_prefix(prior=None, depth_info=None):
    """Scale reference and camera-distance text that QuantiPhy rows carry next to the question.

    Every QuantiPhy question comes with a `ground_truth_prior` (for example "length of boat =
    3.62m"), the one real-world scale the answer depends on, and 3D rows also carry
    `depth_info`. Both are public inputs, not labels. The wording follows the official
    benchmark's `build_context_prefix` (PaulineLi/QuantiPhy, model_run_example/
    run_API_results.py, MIT licence, Copyright (c) 2025 Puyin Li).
    """
    parts = []
    prior_text = _present(prior)
    if prior_text:
        parts.append(f"Given that {prior_text}.")
    depth_text = _present(depth_info)
    if depth_text:
        parts.append("Additionally, you have the following information about the distance between "
                     f"the objects in the video and the shooting camera: {depth_text}")
    if not parts:
        return ""
    context = " ".join(parts).strip()
    if context[-1] not in ".!?":
        context += "."
    return context + " "


def record_context(record):
    """Context prefix for a CSV/parquet row (`ground_truth_prior` or `prior`, plus `depth_info`)."""
    prior = record.get("ground_truth_prior")
    if not _present(prior):
        prior = record.get("prior")
    return context_prefix(prior, record.get("depth_info"))


def build_messages(question, extra="", context=""):
    text = str(context or "") + str(question).strip() + ANSWER_SUFFIX + extra
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": text}]},
    ]


def render_prompt(processor, question, extra="", context=""):
    """Render the full prompt text, ending where the model's answer begins."""
    options = {}
    # Only pass enable_thinking when the template declares it; otherwise transformers
    # warns that it is an unknown processor argument.
    if "enable_thinking" in str(getattr(processor, "chat_template", "") or ""):
        options["enable_thinking"] = False
    text = processor.apply_chat_template(
        build_messages(question, extra, context),
        tokenize=False,
        add_generation_prompt=True,
        **options,
    )
    return close_thinking(text)
