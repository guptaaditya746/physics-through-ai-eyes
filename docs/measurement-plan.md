# Measurement plan

The challenge asks for numerical estimates from video. A plausible value is not enough: each estimate should be tied to visible evidence, scale, and time.

## Measurement record

For each video and requested quantity, keep:

| Field | Meaning |
| --- | --- |
| `video_id` | Stable video identifier |
| `quantity` | Quantity and unit, such as speed in m/s |
| `reference_object` | Known real-world length used for scale |
| `reference_pixels` | Measured image length of that object |
| `object_positions` | Image coordinates at recorded timestamps |
| `timestamps_seconds` | Times associated with the positions |
| `estimate` | Calculated physical value |
| `assumptions` | Camera, perspective, or motion assumptions |

The official benchmark schema wins if it differs from this suggested record.

## Basic calculation

If a reference object of known length $L$ spans $p$ pixels, the scale is $L/p$ real-world units per pixel. If an object moves $\Delta p$ pixels over $\Delta t$ seconds, a first speed estimate is:

$$v \approx \frac{\Delta p}{\Delta t}\cdot\frac{L}{p}$$

This estimate assumes the object and reference are at comparable depth, the camera geometry is suitable, and the chosen positions are measured consistently. Perspective, camera motion, occlusion, and uncertain timestamps can make it wrong.

## Pipeline stages

1. Read the benchmark metadata and validate units.
2. Locate the reference object and moving object in selected frames.
3. Convert image displacement to physical displacement with the scale estimate.
4. Compute the requested quantity and preserve units.
5. Compare against the official target with the official error metric.
6. Save measurements and assumptions so a reviewer can reproduce the calculation.

## Current scope and attribution

`tracking.py` turns supplied pixel tracks into speed or acceleration. It does not detect objects or estimate camera motion; the video-model path (`model_inference.py`) is separate and answers directly from frames. The [QuantiPhy benchmark and starter code](https://github.com/PaulineLi/QuantiPhy) define the official task interface. [ComTrackB](https://github.com/SuperCuteCC/ComTrackB) is the published first-place Open-Weight Track solution linked for study; its code is not included in this repository.
