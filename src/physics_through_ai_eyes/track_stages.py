"""Kedro nodes for turning tracked pixels into physical motion estimates."""
from .tracking import speed_from_track, acceleration_from_track


def estimate_motion(record):
    common = (
        record["positions_px"],
        record["timestamps_s"],
        record["reference_length"],
        record["reference_pixels"],
    )
    quantity = record.get("quantity", "speed")
    if quantity == "speed":
        estimate = speed_from_track(*common)
    elif quantity == "acceleration":
        estimate = acceleration_from_track(*common)
    else:
        raise ValueError("quantity must be 'speed' or 'acceleration'")
    return {"quantity": quantity, **estimate, "video_id": record.get("video_id")}


def describe_motion(estimate):
    return {
        **estimate,
        "status": "calculated from supplied frame tracks; not a VLM prediction",
        "scale_limit": "Perspective and camera motion are not corrected.",
    }
