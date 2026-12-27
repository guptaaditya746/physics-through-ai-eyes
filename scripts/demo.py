"""Measure size, speed and acceleration from MADE-UP frames, then score the numbers. CPU, a few seconds.

Usage:
  python scripts/demo.py                    # one scene, then three checks; writes charts and demo.json
  python scripts/demo.py --frames 4         # the same scene, seen in only 4 frames
  python scripts/demo.py --scale-error -20  # the same scene, with a ruler that is 20% too short

Plain geometry on simple drawings. No AI model runs here, so nothing here says what a model can do.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from physics_through_ai_eyes.intervals import bootstrap_interval, few_groups_interval  # noqa: E402
from physics_through_ai_eyes.mra import row_mra  # noqa: E402
from physics_through_ai_eyes.synth_scenes import FPS, SECONDS, render_frame  # noqa: E402
from physics_through_ai_eyes.tracking import acceleration_from_track, speed_from_track  # noqa: E402

BLUE, ORANGE, GREEN, GREY = "#1f77e0", "#f97230", "#00b894", "#666666"
TIMES = [i / FPS for i in range(int(SECONDS * FPS))]
BOX_WIDTH = 0.60  # metres. The one real-world size we are told: the ruler of the scene
DIAMETER, START_SPEED, ACCELERATION = 0.30, 0.30, 0.40  # hidden from the measurement
FRAME_COUNTS = (3, 4, 6, 10, 15, 30)


def make_example():
    """A red ball rolls to the right and gets faster. A green box of known width stands still."""
    def thing(name, colour, shape, size, x):
        return {"name": name, "colour": colour, "shape": shape, "w": size, "h": size,
                "p0": [x, size / 2 - 1.2, 4.0], "v": [0.0] * 3, "a": [0.0] * 3}
    ball, box = thing("red ball", "red", "ball", DIAMETER, -1.7), thing("green box", "green", "box", BOX_WIDTH, 1.6)
    ball["v"][0], ball["a"][0] = START_SPEED, ACCELERATION
    return {"camera_height": 1.2, "objects": [ball, box]}


def true_answers():
    seconds = TIMES[-1]
    return {"diameter": DIAMETER, "average speed": START_SPEED + ACCELERATION * seconds / 2, "acceleration": ACCELERATION}


def find(frame, colour):
    """(centre x, centre y, width) in pixels of the red ball or the green box, from the colours only."""
    r, g, b = (frame[..., i].astype(int) for i in range(3))
    mask = (r > 2 * g) & (r > 2 * b) if colour == "red" else (g > 2 * r) & (g > b)
    rows, columns = np.where(mask)
    if colour == "green":  # the lower half shows only the front of the box, not its slanted top
        columns = columns[rows > rows.mean()]
    return ((columns.min() + columns.max()) / 2, (rows.min() + rows.max()) / 2,
            float(columns.max() - columns.min() + 1))


def measure(frames, times, box_width=BOX_WIDTH):
    """Pixels to metres to numbers. Uses only the frames, their times and the known box width."""
    seen = [find(frame, "red") for frame in frames]
    ruler = find(frames[0], "green")[2]
    track = [(x, y) for x, y, _ in seen]
    answers = {"diameter": float(np.median([width for *_, width in seen])) * box_width / ruler,
               "average speed": speed_from_track(track, times, box_width, ruler)["value"]}
    if len(frames) >= 3:
        answers["acceleration"] = acceleration_from_track(track, times, box_width, ruler)["value"]
    return {"answers": answers, "track_px": track, "ruler_px": ruler, "ball_px": seen[0][2]}


def one_scene(frame_count=len(TIMES), scale_error=0.0):
    keep = np.linspace(0, len(TIMES) - 1, frame_count).round().astype(int)
    times = [TIMES[i] for i in keep]
    frames = [render_frame(make_example(), t) for t in times]
    result = measure(frames, times, BOX_WIDTH * (1 + scale_error))
    truth = true_answers()
    rows = {name: {"truth": truth[name], "measured": result["answers"].get(name),
                   "mra": row_mra(result["answers"].get(name), truth[name]) or 0.0} for name in truth}
    return {"times": times, "track_px": result["track_px"], "ruler_px": result["ruler_px"], "ball_px": result["ball_px"],
            "metres_per_pixel": BOX_WIDTH * (1 + scale_error) / result["ruler_px"], "rows": rows,
            "mean_mra": sum(r["mra"] for r in rows.values()) / len(rows)}, frames


def frame_check(tracks=300, jitter=4.0, seed=0):
    """Average acceleration score when the ball position is off by about four pixels, for 3 to 30 frames.

    Two ways to use the same frames: only the first and last step, or a curve through every frame.
    """
    rng = np.random.default_rng(seed)
    scores = {"first and last step": [], "curve through all frames": []}
    for count in FRAME_COUNTS:
        times = np.array(TIMES)[np.linspace(0, len(TIMES) - 1, count).round().astype(int)]
        ends, curve = [], []
        for _ in range(tracks):
            speed, acceleration = rng.uniform(20, 60), rng.uniform(20, 60)  # pixels per second (squared)
            x = speed * times + acceleration * times ** 2 / 2 + rng.normal(0, jitter, count)
            ends.append(row_mra(acceleration_from_track([(v, 0) for v in x], times, 1.0, 1.0)["value"], acceleration))
            curve.append(row_mra(2 * np.polyfit(times, x, 2)[0], acceleration))
        scores["first and last step"].append(float(np.mean(ends)))
        scores["curve through all frames"].append(float(np.mean(curve)))
    return {"frames": list(FRAME_COUNTS), "tracks": tracks, "jitter_px": jitter, "mean_mra": scores}


def scale_check():
    """Everything else is perfect; only the ruler is wrong. The error goes straight into every answer."""
    errors = list(range(-60, 61))
    return {"scale_error_percent": errors, "mra": [row_mra(1 + e / 100, 1.0) or 0.0 for e in errors]}


def interval_check(datasets=1000, seed=0):
    """Two settings that are equally good, 24 made-up videos, 7 questions each. How often does a
    95% interval contain the true difference, zero? It should be 95 times out of 100."""
    rng = np.random.default_rng(seed)
    video = np.repeat(np.arange(24), 7)
    category = video % 4
    hits = {"questions": 0, "videos": 0, "videos, strict": 0}
    for number in range(datasets):
        shared = rng.normal(0, 0.15, 24)[video]  # a whole video can suit one setting better
        difference = shared + rng.normal(0, 0.25, len(video))
        for name, (low, high) in {
                "questions": bootstrap_interval(difference, category, None, 1000, number)[:2],
                "videos": bootstrap_interval(difference, category, video, 1000, number)[:2],
                "videos, strict": few_groups_interval(difference, category, video)}.items():
            hits[name] += low <= 0 <= high
    return {"datasets": datasets, "videos": 24, "questions": len(video),
            "share_containing_the_truth": {name: count / datasets for name, count in hits.items()}}


def _finish(figure, path, note, plain=()):
    for axis in figure.axes:
        if axis in plain:
            continue
        axis.grid(color="#e8e8e8", lw=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    figure.text(0.01, 0.012, note, fontsize=8.5, color=GREY)
    figure.savefig(path, dpi=130, metadata={"Software": None})


def draw_scene(scene, frames, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(12, 6.6))
    top = figure.add_gridspec(1, 4, left=0.02, right=0.98, top=0.93, bottom=0.56, wspace=0.05)
    pictures = []
    for column, index in enumerate((0, 10, 20, 29)):
        axis = figure.add_subplot(top[column])
        axis.imshow(frames[index])
        x, y = scene["track_px"][index]
        axis.plot([p[0] for p in scene["track_px"][: index + 1]], [p[1] for p in scene["track_px"][: index + 1]],
                  color="white", lw=1.5)
        axis.plot(x, y, "+", color="white", ms=11, mew=2)
        axis.set_title(f"{scene['times'][index]:.1f} s", fontsize=11)
        axis.set_xticks([])
        axis.set_yticks([])
        if column == 0:
            axis.text(0.98, 0.95, f"box: {scene['ruler_px']:.0f} px = {BOX_WIDTH:.2f} m", transform=axis.transAxes,
                      ha="right", va="top", fontsize=9, bbox={"color": "white", "alpha": 0.85, "lw": 0})
        pictures.append(axis)
    bottom = figure.add_gridspec(1, 2, left=0.07, right=0.98, top=0.46, bottom=0.13, wspace=0.27)
    left, right = figure.add_subplot(bottom[0]), figure.add_subplot(bottom[1])
    t = np.array(scene["times"])
    moved = (np.array([p[0] for p in scene["track_px"]]) - scene["track_px"][0][0]) * scene["metres_per_pixel"]
    left.plot(t, START_SPEED * t + ACCELERATION * t ** 2 / 2, color=GREY, lw=1.5, label="truth")
    left.plot(t, moved, "o", color=BLUE, ms=5, label="measured from the frames")
    left.set_title("The path in metres", fontsize=11)
    left.set(xlabel="time (s)", ylabel="distance moved (m)")
    left.legend(frameon=False, fontsize=9)
    names = list(scene["rows"])[::-1]
    for y, name in enumerate(names):
        row = scene["rows"][name]
        right.barh(y, 100 * (row["measured"] / row["truth"] - 1), color=BLUE, height=0.5)
        right.text(11, y, f"score {row['mra']:.1f}", va="center", fontsize=10)
    right.axvline(0, color="#333333", lw=1)
    right.set_yticks(range(len(names)), names)
    right.set_xlim(-10, 14)
    right.set_xlabel("error of the measured number (%)")
    right.set_title("Error and score of each answer", fontsize=11)
    _finish(figure, path, "MADE-UP scene, plain geometry. No AI model was used.", pictures)


def draw_checks(frames, scale, interval, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, (a, b, c) = plt.subplots(1, 3, figsize=(13, 4.5))
    figure.subplots_adjust(left=0.055, right=0.985, top=0.9, bottom=0.2, wspace=0.27)
    for (name, values), colour, marker in zip(frames["mean_mra"].items(), (ORANGE, BLUE), ("s", "o")):
        a.plot(range(len(FRAME_COUNTS)), values, color=colour, marker=marker, lw=2, label=name)
    a.set_xticks(range(len(FRAME_COUNTS)), FRAME_COUNTS)
    a.set(xlabel="frames used", ylabel="average score (MRA)", ylim=(0, 1.02))
    a.set_title("Acceleration, positions off by about 4 pixels", fontsize=11)
    a.legend(frameon=False, fontsize=9, loc="lower left")
    b.step(scale["scale_error_percent"], scale["mra"], where="mid", color=BLUE, lw=2)
    b.set(xlabel="error of the ruler (%)", ylabel="score (MRA)", ylim=(0, 1.05))
    b.set_title("Wrong ruler, everything else perfect", fontsize=11)
    shares = interval["share_containing_the_truth"]
    bars = c.bar(range(3), [100 * v for v in shares.values()], color=[ORANGE, BLUE, GREEN], width=0.6)
    c.bar_label(bars, fmt="%.0f%%", label_type="center", fontsize=13, color="white", fontweight="bold")
    c.axhline(95, color="#333333", lw=1.2, ls="--")
    c.text(-0.42, 96, "goal: 95%", fontsize=9, va="bottom")
    c.set_xticks(range(3), ["resample\nquestions", "resample\nvideos", "videos,\nstrict"])
    c.set(ylabel="intervals that contain the truth (%)", ylim=(0, 109))
    c.set_title("Are 95% intervals honest?", fontsize=11)
    _finish(figure, path, "MADE-UP data, plain geometry. No AI model was used.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, help=f"how many frames to use, 2 to {len(TIMES)}")
    parser.add_argument("--scale-error", type=float, help="error of the known box width in percent, for example -20")
    parser.add_argument("--out", default="demo_output")
    args = parser.parse_args(argv)
    if args.frames is not None and not 2 <= args.frames <= len(TIMES):
        parser.error(f"--frames must be 2 to {len(TIMES)}")
    if args.scale_error is not None and not -100 < args.scale_error <= 1000:
        parser.error("--scale-error must be above -100")
    scene, frames = one_scene(args.frames or len(TIMES), (args.scale_error or 0) / 100)
    print("MADE-UP SCENE, plain geometry, no AI model\n")
    print(f"ruler: the box is {scene['ruler_px']:.0f} pixels wide, so 1 pixel = {1000 * scene['metres_per_pixel']:.2f} mm")
    print(f"frames used: {len(frames)}\n")
    print(f"{'':15s} {'truth':>8} {'measured':>9} {'score':>6}")
    for name, row in scene["rows"].items():
        shown = "-" if row["measured"] is None else f"{row['measured']:.3f}"
        print(f"{name:15s} {row['truth']:>8.3f} {shown:>9} {row['mra']:>6.2f}")
    print(f"average score (MRA): {scene['mean_mra']:.2f}")
    if args.frames is not None or args.scale_error is not None:
        return
    checks = {"frame_check": frame_check(), "scale_check": scale_check(), "interval_check": interval_check()}
    print("\nAcceleration score by number of frames (positions off by about 4 pixels):")
    print("  frames                   " + " ".join(f"{n:>5}" for n in FRAME_COUNTS))
    for name, values in checks["frame_check"]["mean_mra"].items():
        print(f"  {name:24s} " + " ".join(f"{v:5.2f}" for v in values))
    print("\n95% intervals that contain the truth (two equal settings, 24 made-up videos):")
    for name, share in checks["interval_check"]["share_containing_the_truth"].items():
        print(f"  {name:15s} {share:.1%}")
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = {"warning": "made-up scenes and plain geometry; says nothing about any AI model",
              "one_scene": scene, **checks}
    (out / "demo.json").write_text(json.dumps(result, indent=1) + "\n")
    draw_scene(scene, frames, out / "scene.png")
    draw_checks(checks["frame_check"], checks["scale_check"], checks["interval_check"], out / "checks.png")
    print(f"\nWrote demo.json, scene.png and checks.png to {out}/")


if __name__ == "__main__":
    main()
