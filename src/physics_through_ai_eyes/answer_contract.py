"""Whole-answer parser for the challenge's simple scalar and unit outputs."""
import math
import re
from decimal import Decimal, InvalidOperation

_NUMBER = re.compile(r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(.*?)\s*$")
_ALIASES = {
    "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "centimeter": "cm", "centimeters": "cm", "centimetre": "cm", "centimetres": "cm",
    "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "millimetres": "mm",
    "second": "s", "seconds": "s",
}


def canonical_unit(unit):
    text = str(unit).strip().lower().replace("−", "-").replace("²", "^2")
    text = re.sub(r"\s+", "", text)
    text = text.replace("per", "/")
    for word, abbreviation in _ALIASES.items():
        text = re.sub(rf"\b{word}\b", abbreviation, text)
    text = text.replace("meters", "m").replace("metres", "m")
    text = re.sub(r"/s(?:\^?1)?$", "/s", text)
    text = re.sub(r"/s(?:\^?2|2)$", "/s^2", text)
    return text if text in {"m", "cm", "mm", "m/s", "cm/s", "mm/s",
                            "m/s^2", "cm/s^2", "mm/s^2"} else None


def parse_answer(text, expected_unit, allow_negative=True):
    """Parse a complete numeric answer, rejecting prose, non-finite values and unit mismatch."""
    match = _NUMBER.fullmatch(str(text))
    if not match:
        raise ValueError("Answer must be one finite number followed by a unit")
    number, unit_text = match.groups()
    unit = canonical_unit(unit_text)
    expected = canonical_unit(expected_unit)
    if unit is None or expected is None:
        raise ValueError("Unit is missing or unsupported")
    if unit != expected:
        raise ValueError(f"Expected {expected}, received {unit}; no scale conversion was applied")
    try:
        value = float(Decimal(number))
    except (InvalidOperation, ValueError, OverflowError) as error:
        raise ValueError("Answer is not a valid number") from error
    if not math.isfinite(value):
        raise ValueError("Answer must be finite")
    if not allow_negative and value < 0:
        raise ValueError("This quantity must be non-negative")
    return {"value": value, "unit": unit}
