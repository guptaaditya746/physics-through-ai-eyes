"""Validate a generated physical measurement and prepare a report."""
import math
import re

NUMBER = re.compile(r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(m/s²|cm/s²|m/s|cm/s|mm|cm|m)\s*$")

def parse_measurement(data):
    match = NUMBER.fullmatch(data["answer"])
    if not match:
        raise ValueError("Answer must contain one number followed by a supported unit")
    value = float(match.group(1))
    if not math.isfinite(value) or value < 0:
        raise ValueError("Measurement must be finite and non-negative")
    if match.group(2) != data["expected_unit"]:
        raise ValueError("Answer unit does not match expected_unit")
    return {"value": value, "unit": match.group(2)}

def make_report(measurement):
    return {**measurement, "status": "validated example; no video model was run"}
