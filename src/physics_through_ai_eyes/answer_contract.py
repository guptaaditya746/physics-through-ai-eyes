"""Whole-answer parser for the challenge's simple scalar and unit outputs."""
import math
import re
from decimal import Decimal, InvalidOperation

_NUMBER = re.compile(r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(.*?)\s*$")
_UNIT_PATTERN = re.compile(
    r"\bin\s+((?:millimeters?|millimetres?|centimeters?|centimetres?|meters?|metres?|"
    r"mm|cm|m|seconds?|s)(?:\s*/\s*(?:seconds?|s)(?:\s*(?:\^\s*2|\*\*\s*2|²|2))?)?)",
    re.IGNORECASE,
)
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
    text = re.sub(r"/s(?:\^?1)?$", "/s", text)
    text = re.sub(r"/s(?:\^?2|2)$", "/s^2", text)
    valid = {"m", "cm", "mm", "m/s", "cm/s", "m/s^2", "cm/s^2"}
    return text if text in valid else None


def requested_unit(question):
    """Read one unambiguous unit from a question such as 'Estimate speed in m/s'."""
    matches = [canonical_unit(match.group(1)) for match in _UNIT_PATTERN.finditer(str(question))]
    if not matches or None in matches or len(set(matches)) != 1:
        raise ValueError("Question must specify one unambiguous supported unit")
    return matches[0]


def quantity_allows_negative(question):
    """Keep vector quantities signed and reject negative scalar magnitudes."""
    q = str(question).casefold()
    if re.search(r"\bmagnitude\b", q):
        return False
    if re.search(r"\b(velocity|acceleration|displacement|coordinate|position)\b", q):
        return True
    if re.search(r"\b(speed|distance|length|width|height|diameter|radius|circumference|thickness|perimeter)\b", q):
        return False
    return True

def significant_digits(number):
    mantissa = re.split("[eE]", number.lstrip("+-"))[0]
    digits = mantissa.replace(".", "").lstrip("0")
    if "." not in mantissa:
        digits = digits.rstrip("0")
    return max(1, len(digits))


def parse_answer(text, expected_unit, allow_negative=True, max_significant_digits=6,
                 require_unit=True):
    """Parse a complete numeric answer, rejecting prose, non-finite values and unit mismatch.

    With `require_unit=False` a bare number is read as being in the expected unit. That is
    reasonable because the question states the unit, but it is looser than the published
    recipe; a wrong unit is still rejected.
    """
    match = _NUMBER.fullmatch(str(text))
    if not match:
        raise ValueError("Answer must be one finite number followed by a unit")
    number, unit_text = match.groups()
    expected = canonical_unit(expected_unit)
    unit = expected if (not unit_text.strip() and not require_unit) else canonical_unit(unit_text)
    if unit is None or expected is None:
        raise ValueError("Unit is missing or unsupported")
    if unit != expected:
        raise ValueError(f"Expected {expected}, received {unit}; no scale conversion was applied")
    try:
        decimal = Decimal(number)
        value = float(decimal)
    except (InvalidOperation, ValueError, OverflowError) as error:
        raise ValueError("Answer is not a valid number") from error
    if not decimal.is_finite() or not math.isfinite(value):
        raise ValueError("Answer must be finite")
    if decimal != 0 and value == 0:
        raise ValueError("Answer is too small to represent as a float")
    if max_significant_digits is not None and significant_digits(number) > int(max_significant_digits):
        raise ValueError("Answer has too many significant digits")
    if not allow_negative and value < 0:
        raise ValueError("This quantity must be non-negative")
    return {"value": value, "unit": unit}
