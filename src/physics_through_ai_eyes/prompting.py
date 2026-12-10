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


def build_messages(question, extra=""):
    text = str(question).strip() + ANSWER_SUFFIX + extra
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": text}]},
    ]


def render_prompt(processor, question, extra=""):
    """Render the full prompt text, ending where the model's answer begins."""
    options = {}
    # Only pass enable_thinking when the template declares it; otherwise transformers
    # warns that it is an unknown processor argument.
    if "enable_thinking" in str(getattr(processor, "chat_template", "") or ""):
        options["enable_thinking"] = False
    text = processor.apply_chat_template(
        build_messages(question, extra),
        tokenize=False,
        add_generation_prompt=True,
        **options,
    )
    return close_thinking(text)
