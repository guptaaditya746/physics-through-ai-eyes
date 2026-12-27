"""Physical quantities from manually or automatically tracked video coordinates.

Coordinates are pixel positions in a fixed image plane. The caller must provide a
known object length at approximately the same depth and time in seconds.
"""


def _positive(value, name):
    value = float(value)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def scale_from_reference(reference_length, reference_pixels):
    """Return real-world units per pixel from a known reference length."""
    return float(reference_length) / _positive(reference_pixels, "reference_pixels")


def speed_from_track(positions_px, timestamps_s, reference_length, reference_pixels, reference_unit="m"):
    """Estimate average speed from a sequence of (x, y) positions and timestamps."""
    positions = [tuple(map(float, xy)) for xy in positions_px]
    times = [float(t) for t in timestamps_s]
    if len(positions) != len(times) or len(positions) < 2:
        raise ValueError("Provide at least two position/time pairs")
    if any(len(xy) != 2 for xy in positions):
        raise ValueError("Each image position must contain x and y")
    if any(t2 <= t1 for t1, t2 in zip(times, times[1:])):
        raise ValueError("Timestamps must be strictly increasing")
    dx = positions[-1][0] - positions[0][0]
    dy = positions[-1][1] - positions[0][1]
    elapsed = times[-1] - times[0]
    pixel_distance = (dx * dx + dy * dy) ** 0.5
    if reference_unit not in {"m", "cm", "mm"}:
        raise ValueError("reference_unit must be m, cm, or mm")
    scale = scale_from_reference(reference_length, reference_pixels)
    return {
        "value": pixel_distance * scale / elapsed,
        "unit": f"{reference_unit}/s",
        "pixel_displacement": pixel_distance,
        "elapsed_seconds": elapsed,
        "assumption": "Fixed camera and comparable depth for object and reference.",
    }


def acceleration_from_track(positions_px, timestamps_s, reference_length, reference_pixels, reference_unit="m"):
    """Estimate average acceleration from endpoint finite-difference velocities."""
    positions = [tuple(map(float, xy)) for xy in positions_px]
    times = [float(t) for t in timestamps_s]
    if len(positions) != len(times) or len(positions) < 3:
        raise ValueError("At least three position/time pairs are needed for acceleration")
    if any(len(xy) != 2 for xy in positions):
        raise ValueError("Each image position must contain x and y")
    if any(t2 <= t1 for t1, t2 in zip(times, times[1:])):
        raise ValueError("Timestamps must be strictly increasing")
    if reference_unit not in {"m", "cm", "mm"}:
        raise ValueError("reference_unit must be m, cm, or mm")
    scale = scale_from_reference(reference_length, reference_pixels)
    dt_first = times[1] - times[0]
    dt_last = times[-1] - times[-2]
    first = ((positions[1][0] - positions[0][0]) / dt_first,
             (positions[1][1] - positions[0][1]) / dt_first)
    last = ((positions[-1][0] - positions[-2][0]) / dt_last,
            (positions[-1][1] - positions[-2][1]) / dt_last)
    change = (((last[0] - first[0]) ** 2 + (last[1] - first[1]) ** 2) ** 0.5) * scale
    elapsed = times[-1] - times[0]
    # Each velocity belongs to the middle of its own step, so the time between the two
    # velocities is shorter than the whole track. Dividing by `elapsed` made the result too
    # small (by half for three frames).
    between = elapsed - (dt_first + dt_last) / 2
    return {
        "value": change / between,
        "unit": f"{reference_unit}/s^2",
        "elapsed_seconds": elapsed,
        "assumption": "Fixed camera, constant scale, and endpoint finite-difference velocities.",
    }
