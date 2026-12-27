"""Procedural QuantiPhy-style scenes with exact ground truth (no OpenGL, no third-party assets).

Each scene is rendered with a pinhole camera in pure NumPy/Pillow: shaded spheres and boxes
over a ground plane with a perspective grid. Every answer comes from the simulator state,
so labels are exact and the videos cannot overlap QuantiPhy's footage.

    python -m physics_through_ai_eyes.synth_scenes --out DIR --train 3000 --test 600

writes DIR/videos/<video_id>.mp4, DIR/questions_{train,test}.csv (the validation CSV layout,
with ground_truth_posterior) and DIR/train.json (rows for training_cli). Train and test use
disjoint seeds, so every test scene is a family never seen in training.

Known gap: the scenes are simple primitives. A model that improves here may not improve on
real footage; that transfer is exactly what run 3 measures.
"""
import argparse
import csv
import json
import math
import random
from pathlib import Path

WIDTH, HEIGHT, FPS, SECONDS = 448, 336, 10, 3.0
FOCAL = 0.9 * WIDTH
COLOURS = {"red": (214, 48, 49), "blue": (9, 132, 227), "green": (0, 184, 148), "yellow": (253, 203, 110),
           "purple": (108, 92, 231), "orange": (225, 112, 85), "white": (236, 240, 241), "black": (45, 52, 54)}
WORLDS = {  # name: (size range m, depth range m, speed range m/s, accel range m/s^2, length unit, camera height m)
    "tabletop": ((0.03, 0.25), (0.8, 2.0), (0.05, 0.4), (0.05, 0.4), "cm", 0.35),
    "room": ((0.15, 1.2), (2.5, 7.0), (0.3, 1.5), (0.2, 1.2), "m", 1.2),
    "street": ((0.5, 4.5), (12.0, 45.0), (2.0, 12.0), (0.8, 4.0), "m", 1.6),
}
CSV_COLUMNS = ["", "video_id", "video_source", "video_type", "fps", "inference_type", "question",
               "ground_truth_prior", "depth_info", "ground_truth_posterior"]


def _round(value):
    return float(f"{value:.3g}")


def _length_unit_factor(unit):
    return 100.0 if unit == "cm" else 1.0


def make_scene(seed):
    """Sample a scene description (objects, motion, camera) from one integer seed."""
    rng = random.Random(seed)
    world = rng.choice(list(WORLDS))
    (smin, smax), (zmin, zmax), (vmin, vmax), (amin, amax), unit, cam_h = WORLDS[world]
    three_d = rng.random() < 0.5
    names = rng.sample(list(COLOURS), 3)
    objects = []
    zmin = max(zmin, FOCAL * cam_h / (0.42 * HEIGHT))  # keep the ground contact point inside the frame
    zmax = max(zmax, zmin * 1.5)
    z_plane = rng.uniform(zmin, zmax)

    def half_width_at(z):  # metres visible either side at depth z
        return 0.42 * WIDTH * z / FOCAL

    lanes = rng.sample([-0.55, 0.0, 0.55], 3)
    for index, colour in enumerate(names):
        shape = rng.choice(["ball", "box"])
        size = rng.uniform(smin, smax)
        dims = (size, size) if shape == "ball" else (size, size * rng.uniform(0.5, 1.5))
        z = rng.uniform(zmin, zmax) if three_d else z_plane
        x = (lanes[index] + rng.uniform(-0.1, 0.1)) * half_width_at(z)
        y = -cam_h + dims[1] / 2  # resting on the ground plane
        objects.append({"name": f"{colour} {shape}", "colour": colour, "shape": shape,
                        "w": dims[0], "h": dims[1], "p0": [x, y, z], "v": [0.0, 0.0, 0.0], "a": [0.0, 0.0, 0.0]})
    # object 0 and 1 move; object 2 stays still
    for obj in objects[:2]:
        speed = rng.uniform(vmin, vmax)
        heading = rng.uniform(-0.35, 0.35) if three_d else 0.0  # radians towards/away from the camera
        sign = rng.choice([-1, 1])
        obj["v"] = [sign * speed * math.cos(heading), 0.0, speed * math.sin(heading)]
        if rng.random() < 0.5:
            acc = rng.uniform(amin, amax)
            obj["a"] = [sign * acc * math.cos(heading), 0.0, acc * math.sin(heading)]
        # keep the whole path in view: shrink speed and acceleration together if needed,
        # then centre the path on the object's lane
        travel = obj["v"][0] * SECONDS + 0.5 * obj["a"][0] * SECONDS ** 2
        allowed = 0.9 * half_width_at(obj["p0"][2] + min(0.0, obj["v"][2] * SECONDS))
        if abs(travel) > allowed:
            scale = allowed / abs(travel)
            obj["v"] = [c * scale for c in obj["v"]]
            obj["a"] = [c * scale for c in obj["a"]]
            travel *= scale
        obj["p0"][0] -= travel / 2
    return {"seed": seed, "world": world, "three_d": three_d, "unit": unit, "camera_height": cam_h,
            "objects": objects}


def position(obj, t):
    return [obj["p0"][i] + obj["v"][i] * t + 0.5 * obj["a"][i] * t * t for i in range(3)]


def velocity(obj, t):
    return [obj["v"][i] + obj["a"][i] * t for i in range(3)]


def _norm(vector):
    return math.sqrt(sum(c * c for c in vector))


def _project(point):
    x, y, z = point
    return (WIDTH / 2 + FOCAL * x / z, HEIGHT / 2 - FOCAL * y / z)


def render_frame(scene, t):
    """Draw one frame as an RGB uint8 array."""
    import numpy as np
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(image)
    horizon = HEIGHT / 2
    for row in range(HEIGHT):  # sky gradient, then ground
        if row < horizon:
            shade = int(200 - 60 * row / horizon)
            draw.line([(0, row), (WIDTH, row)], fill=(shade - 40, shade - 10, 235))
        else:
            shade = int(150 - 50 * (row - horizon) / horizon)
            draw.line([(0, row), (WIDTH, row)], fill=(shade, shade - 5, shade - 25))
    cam_h = scene["camera_height"]
    for depth in [cam_h * k for k in (1, 1.5, 2, 3, 4.5, 7, 11, 17, 26, 40, 60)]:  # ground grid (depth lines)
        y_pix = horizon + FOCAL * cam_h / depth
        if y_pix < HEIGHT:
            draw.line([(0, y_pix), (WIDTH, y_pix)], fill=(95, 90, 70))
    for lateral in range(-12, 13):  # ground grid (lines towards the horizon)
        x_world = lateral * cam_h
        near, far = _project([x_world, -cam_h, cam_h]), _project([x_world, -cam_h, 200 * cam_h])
        draw.line([near, far], fill=(95, 90, 70))
    for obj in sorted(scene["objects"], key=lambda o: -position(o, t)[2]):  # far to near
        x, y, z = position(obj, t)
        colour = COLOURS[obj["colour"]]
        foot = _project([x, -cam_h, z])
        shadow = FOCAL * obj["w"] / z / 2
        draw.ellipse([foot[0] - shadow, foot[1] - shadow * 0.18, foot[0] + shadow, foot[1] + shadow * 0.18],
                     fill=(60, 58, 50))
        if obj["shape"] == "ball":
            cx, cy = _project([x, y, z])
            radius = FOCAL * obj["w"] / 2 / z
            for step in range(8, 0, -1):  # simple radial shading
                k = step / 8
                fill = tuple(int(c * (0.55 + 0.45 * (1 - k)) + 40 * (1 - k)) for c in colour)
                r = radius * k
                draw.ellipse([cx - r - radius * 0.25 * (1 - k), cy - r - radius * 0.25 * (1 - k),
                              cx + r - radius * 0.25 * (1 - k), cy + r - radius * 0.25 * (1 - k)], fill=fill)
        else:
            left, top = _project([x - obj["w"] / 2, y + obj["h"] / 2, z])
            right, bottom = _project([x + obj["w"] / 2, y - obj["h"] / 2, z])
            draw.rectangle([left, top, right, bottom], fill=colour, outline=tuple(int(c * 0.6) for c in colour))
            depth_px = (right - left) * 0.18
            draw.polygon([(left, top), (left + depth_px, top - depth_px), (right + depth_px, top - depth_px),
                          (right, top)], fill=tuple(min(255, int(c * 1.15) + 20) for c in colour))
    return np.asarray(image)


def write_video(scene, path):
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    frames = [render_frame(scene, i / FPS) for i in range(int(SECONDS * FPS))]
    imageio.mimwrite(str(path), frames, fps=FPS, codec="libx264", quality=8, macro_block_size=16,
                     pixelformat="yuv420p")


def _size_word(obj, rng):
    if obj["shape"] == "ball":
        return "diameter", obj["w"]
    return rng.choice([("width", obj["w"]), ("height", obj["h"])])


def make_question(scene, rng):
    """One question in QuantiPhy's layout: (inference_type, question, prior, depth_info, answer)."""
    unit = scene["unit"]
    factor = _length_unit_factor(unit)
    speed_unit = f"{unit}/s"
    unit_words = {"cm": "cm", "m": "meters"}
    target, other, still = scene["objects"]
    prior_static = rng.random() < 0.5
    target_static = rng.random() < 0.5
    if prior_static:
        reference = rng.choice([other, still])
        word, value = _size_word(reference, rng)
        prior = f"{word} of the {reference['name']} = {_round(value * factor)} {unit}"
    else:
        reference = other
        if any(reference["a"]):
            prior = f"acceleration of the {reference['name']} = {_round(_norm(reference['a']) * factor)} {unit}/s^2"
        else:
            prior = f"speed of the {reference['name']} = {_round(_norm(reference['v']) * factor)} {speed_unit}"
    if target_static:
        if rng.random() < 0.6:
            word, value = _size_word(target, rng)
            question = f"What is the {word} of the {target['name']} in {unit_words[unit]}?"
            answer = value * factor
        else:
            t = rng.choice([0.5, 1.0, 1.5, 2.0, 2.5])
            a, b = position(target, t), position(still, t)
            question = (f"What is the center-to-center distance between the {target['name']} and the "
                        f"{still['name']} at {t} s in {unit_words[unit]}?")
            answer = _norm([a[i] - b[i] for i in range(3)]) * factor
    else:
        if any(target["a"]) and rng.random() < 0.4:
            question = f"What is the magnitude of the acceleration of the {target['name']} in {unit}/s^2?"
            answer = _norm(target["a"]) * factor
        elif any(target["a"]):
            t = rng.choice([0.5, 1.0, 1.5, 2.0, 2.5])
            question = f"What is the speed of the {target['name']} at {t} s in {speed_unit}?"
            answer = _norm(velocity(target, t)) * factor
        else:
            question = f"What is the average speed of the {target['name']} in {speed_unit}?"
            answer = _norm(target["v"]) * factor
    depth_info = ""
    if scene["three_d"]:
        lines = []
        for t in (0.5, 2.5):
            for obj in scene["objects"]:
                distance = _norm(position(obj, t))
                lines.append(f"t={t}s, distance_{obj['name'].replace(' ', '_')}_camera = {distance:.4f} m")
        depth_info = "\n".join(lines)
    inference_type = ("S" if prior_static else "D") + ("S" if target_static else "D")
    return inference_type, question, prior, depth_info, _round(answer)


def build(out, n_train, n_test, seed_offset=0, workers=1):
    """Render scenes and write the CSVs, train.json and a manifest. Returns the manifest."""
    from concurrent.futures import ProcessPoolExecutor

    from .distill_set import format_answer
    from .answer_contract import requested_unit

    out = Path(out)
    splits = {"train": range(seed_offset, seed_offset + n_train),
              "test": range(seed_offset + 10_000_000, seed_offset + 10_000_000 + n_test)}
    jobs, records = [], {"train": [], "test": []}
    for split, seeds in splits.items():
        for seed in seeds:
            scene = make_scene(seed)
            rng = random.Random(seed * 7 + 1)
            inference_type, question, prior, depth_info, answer = make_question(scene, rng)
            video_id = f"synth_{split}_{seed}"
            records[split].append({
                "video_id": video_id, "video_source": "synthetic", "fps": FPS,
                "video_type": f"V{'3' if scene['three_d'] else '2'}SY", "inference_type": inference_type,
                "question": question, "ground_truth_prior": prior, "depth_info": depth_info,
                "ground_truth_posterior": answer, "world": scene["world"], "seed": seed})
            jobs.append((scene, out / "videos" / f"{video_id}.mp4"))
    todo = [job for job in jobs if not job[1].exists()]
    print(f"\033[1;36m▶ rendering {len(todo)} of {len(jobs)} videos with {workers} worker(s)\033[0m", flush=True)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for index, _ in enumerate(pool.map(_write_job, todo, chunksize=8), start=1):
                if index % 200 == 0:
                    print(f"  {index}/{len(todo)} videos", flush=True)
    else:
        for job in todo:
            _write_job(job)
    for split, rows in records.items():
        with (out / f"questions_{split}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            for index, row in enumerate(rows):
                writer.writerow({"": f"{split}-{index}", **row})
    train_rows = []
    for index, row in enumerate(records["train"]):
        unit = requested_unit(row["question"])
        train_rows.append({
            "item_id": f"synth-train-{index}", "video_id": row["video_id"], "family": row["video_id"],
            "video_path": str(out / "videos" / f"{row['video_id']}.mp4"), "question": row["question"],
            "answer": format_answer(row["ground_truth_posterior"], unit), "fps": FPS,
            "prior": row["ground_truth_prior"], "depth_info": row["depth_info"],
            "category": row["inference_type"][:1] + row["video_type"][1:2],
            "label_source": "exact simulator state (synthetic scene)"})
    (out / "train.json").write_text(json.dumps(train_rows, indent=1), encoding="utf-8")
    manifest = {"n_train": n_train, "n_test": n_test, "seed_offset": seed_offset,
                "width": WIDTH, "height": HEIGHT, "fps": FPS, "seconds": SECONDS,
                "categories": {split: _count([r["inference_type"][:1] + r["video_type"][1:2] for r in rows])
                               for split, rows in records.items()},
                "worlds": {split: _count([r["world"] for r in rows]) for split, rows in records.items()}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"  \033[32m✔\033[0m {out}: {manifest['categories']}", flush=True)
    return manifest


def _count(values):
    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def _write_job(job):
    scene, path = job
    write_video(scene, path)
    return str(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--train", type=int, default=3000)
    parser.add_argument("--test", type=int, default=600)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    build(args.out, args.train, args.test, args.seed_offset, args.workers)


if __name__ == "__main__":
    main()
