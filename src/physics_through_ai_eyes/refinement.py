"""Original calibrated RGB micro-scenes. No external assets or model weights."""

import numpy as np

TIME = np.arange(-6, 7) / 10
FOCAL = 180.0


def track(x, z):
    """Render a red marker, detect it without access to the world coordinates."""
    frames = np.zeros((len(x), 9, 320, 3), dtype=np.uint8)
    for frame, u in zip(frames, np.rint(160 + FOCAL * x / z).astype(int), strict=True):
        if not 2 <= u < 318:
            raise ValueError("outside camera")
        frame[2:7, u - 2 : u + 3, 0] = 255
    return np.array([np.where(f[..., 0] > 128)[1].mean() - 160 for f in frames])


def slope(t, x, robust=False):
    if robust:
        i, j = np.triu_indices(len(t), 1)
        return np.median((x[j] - x[i]) / (t[j] - t[i]))
    return np.polyfit(t, x, 1)[0]


def trial(kind, rng):
    v = rng.uniform(1, 2.5)
    z = rng.uniform(3, 5)
    x = v * TIME
    if kind == "bounce":
        e = rng.uniform(0.25, 0.95)
        pixels = track(np.where(TIME <= 0, x, -e * x), z)

        def ratio(n):
            return -slope(TIME[6 : 7 + n], pixels[6 : 7 + n]) / slope(
                TIME[6 - n : 7], pixels[6 - n : 7]
            )

        return [abs(ratio(n) - e) for n in (1, 6)]
    if kind == "depth":
        depth = z + (TIME + 0.6) * rng.uniform(0.8, 2)
        pixels = track(x + 0.65, depth)
        return [abs(slope(TIME, pixels * d / FOCAL) - v) for d in (depth[0], depth)]
    if kind != "robust":
        raise ValueError(kind)
    pixels = track(x, z)
    pixels[rng.choice(len(x), 2, replace=False)] = rng.uniform(-150, 150, 2)
    return [abs(slope(TIME, pixels * z / FOCAL, flag) - v) for flag in (False, True)]


def study(kind, **_):
    names = {
        "depth": ["Flat scale", "Backproject"],
        "robust": ["Least squares", "Median slope"],
        "bounce": ["Adjacent", "Segment fits"],
    }
    rng = np.random.default_rng(746)
    return {
        "names": names[kind],
        "metric": "Absolute restitution error"
        if kind == "bounce"
        else "Absolute speed error (m/s)",
        "unit": "synthetic clips",
        "direction": -1,
        "pairs": np.array([trial(kind, rng) for _ in range(240)]),
        "context": "Synthetic RGB • calibrated pinhole • 13 frames • "
        + {
            "depth": "exact depth for backprojection",
            "robust": "two uniformly misplaced detections",
            "bounce": "known impact time, normal incidence",
        }[kind],
    }
