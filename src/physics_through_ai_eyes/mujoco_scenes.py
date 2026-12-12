"""MuJoCo renderer for the run-3 synthetic scenes: same scenes, same exact answers, realistic look.

    MUJOCO_GL=egl python -m physics_through_ai_eyes.mujoco_scenes --out DIR --train 3000 --test 600

Every scene comes from `synth_scenes.make_scene(seed)` and every question from
`synth_scenes.make_question`, so the labels are identical to the NumPy renderer's for the same
seed. Only the pixels change: MuJoCo draws the objects as mocap bodies on the analytic
trajectories with shadows, specular light, textured floors, a skybox and per-scene random
lighting and floor appearance (domain randomisation). That makes a clean ablation possible:
train on NumPy frames vs MuJoCo frames of the SAME scenes, test on real QuantiPhy video.

The camera reproduces the NumPy pinhole exactly: vertical field of view 2*atan(H/2 / f) with
f = synth_scenes.FOCAL, camera at the origin looking along +depth, ground at -camera_height.
MuJoCo (DeepMind, Apache-2.0) is installed at run time (`pip install mujoco`); rendering needs
an offscreen GL backend: MUJOCO_GL=egl on a GPU node, MUJOCO_GL=osmesa on CPU.
"""
import argparse
import math
import os
import random
from pathlib import Path

from . import synth_scenes as ss

FLOORS = {  # world: list of (texture builtin, rgb1, rgb2, repeat) choices
    "tabletop": [("checker", (0.55, 0.42, 0.30), (0.50, 0.38, 0.27), 6), ("flat", (0.75, 0.73, 0.70), (0.7, 0.7, 0.7), 1),
                 ("checker", (0.85, 0.85, 0.85), (0.25, 0.25, 0.25), 10)],
    "room": [("checker", (0.62, 0.55, 0.45), (0.55, 0.48, 0.40), 12), ("checker", (0.8, 0.8, 0.78), (0.6, 0.6, 0.6), 8),
             ("flat", (0.45, 0.35, 0.30), (0.4, 0.3, 0.3), 1)],
    "street": [("flat", (0.30, 0.30, 0.32), (0.3, 0.3, 0.3), 1), ("checker", (0.35, 0.35, 0.36), (0.32, 0.32, 0.33), 40),
               ("flat", (0.40, 0.45, 0.30), (0.4, 0.4, 0.3), 1)],
}


def fovy_degrees():
    return math.degrees(2 * math.atan(ss.HEIGHT / 2 / ss.FOCAL))


def to_mujoco(point):
    """synth (x right, y up, z depth) -> MuJoCo (x right, y depth, z up)."""
    x, y, z = point
    return (x, z, y)


def scene_xml(scene, look_seed=None):
    """MJCF for one scene; objects are mocap bodies placed per frame."""
    rng = random.Random(scene["seed"] if look_seed is None else look_seed)
    cam_h = scene["camera_height"]
    tex, rgb1, rgb2, repeat = rng.choice(FLOORS[scene["world"]])
    sun = (rng.uniform(-0.6, 0.6), rng.uniform(0.2, 1.0), -1.0)
    sky_top = (rng.uniform(0.35, 0.6), rng.uniform(0.55, 0.75), rng.uniform(0.8, 0.95))
    fmt = lambda v: " ".join(f"{c:.4f}" for c in v)  # noqa: E731
    far = max(60.0, 3 * max(o["p0"][2] for o in scene["objects"]))
    bodies = []
    for i, obj in enumerate(scene["objects"]):
        r, g, b = (c / 255 for c in ss.COLOURS[obj["colour"]])
        if obj["shape"] == "ball":
            geom = f'<geom type="sphere" size="{obj["w"] / 2:.5f}" rgba="{r:.3f} {g:.3f} {b:.3f} 1" material="shiny"/>'
        else:
            geom = (f'<geom type="box" size="{obj["w"] / 2:.5f} {obj["w"] / 2:.5f} {obj["h"] / 2:.5f}" '
                    f'rgba="{r:.3f} {g:.3f} {b:.3f} 1" material="matte"/>')
        bodies.append(f'<body name="o{i}" mocap="true" pos="{fmt(to_mujoco(obj["p0"]))}">{geom}</body>')
    return f"""<mujoco model="scene{scene['seed']}">
  <visual><global offwidth="{ss.WIDTH}" offheight="{ss.HEIGHT}"/>
    <quality shadowsize="4096"/><map znear="0.001" zfar="10"/>
    <headlight ambient="{rng.uniform(0.25, 0.4):.2f} {rng.uniform(0.25, 0.4):.2f} {rng.uniform(0.25, 0.4):.2f}" diffuse="0.3 0.3 0.3"/></visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="{fmt(sky_top)}" rgb2="0.95 0.95 0.95" width="256" height="256"/>
    <texture name="floor" type="2d" builtin="{tex}" rgb1="{fmt(rgb1)}" rgb2="{fmt(rgb2)}" width="512" height="512"/>
    <material name="floor" texture="floor" texrepeat="{repeat} {repeat}" reflectance="{rng.choice([0.0, 0.0, 0.03]):.2f}"/>
    <material name="shiny" specular="0.4" shininess="0.5"/>
    <material name="matte" specular="0.15" shininess="0.1"/>
  </asset>
  <worldbody>
    <light directional="true" castshadow="true" dir="{fmt(sun)}" diffuse="0.8 0.8 0.78" pos="0 0 10"/>
    <geom type="plane" size="{far:.1f} {far:.1f} 0.1" pos="0 {far * 0.9:.1f} {-cam_h:.4f}" material="floor"/>
    <camera name="cam" pos="0 0 0" xyaxes="1 0 0 0 0 1" fovy="{fovy_degrees():.4f}"/>
    {''.join(bodies)}
  </worldbody>
</mujoco>"""


def render_frames(scene):
    import mujoco

    model = mujoco.MjModel.from_xml_string(scene_xml(scene))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, ss.HEIGHT, ss.WIDTH)
    frames = []
    try:
        for k in range(int(ss.SECONDS * ss.FPS)):
            t = k / ss.FPS
            for i, obj in enumerate(scene["objects"]):
                data.mocap_pos[i] = to_mujoco(ss.position(obj, t))
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera="cam")
            frames.append(renderer.render().copy())
    finally:
        renderer.close()
    return frames


def write_video(scene, path):
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(str(path), render_frames(scene), fps=ss.FPS, codec="libx264", quality=8,
                     macro_block_size=16, pixelformat="yuv420p")


def _write_job(job):
    scene, path = job
    write_video(scene, path)
    return str(path)


def build(out, n_train, n_test, seed_offset=0, workers=1):
    """Same CSV/JSON layout and seeds as synth_scenes.build, MuJoCo pixels."""
    original = ss._write_job
    ss._write_job = _write_job  # the builder renders through this hook
    try:
        manifest = ss.build(out, n_train, n_test, seed_offset, workers)
    finally:
        ss._write_job = original
    manifest["renderer"] = f"mujoco ({os.environ.get('MUJOCO_GL', 'default GL')})"
    (Path(out) / "manifest.json").write_text(__import__("json").dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--train", type=int, default=3000)
    parser.add_argument("--test", type=int, default=600)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    os.environ.setdefault("MUJOCO_GL", "egl")
    build(Path(args.out).resolve(), args.train, args.test, args.seed_offset, args.workers)


if __name__ == "__main__":
    main()
