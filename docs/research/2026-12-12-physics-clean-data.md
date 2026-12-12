# Clean supervision for QuantiPhy | 12 December 2026

**Generate 3,000 fresh MuJoCo examples first.** Use original primitives, independently sampled scenes and simulator-state answers. For a second source, use **Physion++ training trajectories**, conditional on checking scale and screening footage. The reported +0.09 MRA gain and teacher exposure are user-reported, **UNVERIFIED**. Restart from the pre-adapter checkpoint. Clean LoRA data alone cannot establish that the base model never saw a benchmark clip. [MuJoCo](https://github.com/google-deepmind/mujoco) · [Physion++ supplement](https://openreview.net/attachment?id=5Exz7eaBXH&name=supplementary_material) · [4B model card](https://huggingface.co/MirroS-Lab/Code-as-World-VL-4B)

## What to exclude

QuantiPhy’s authors rendered Blender scenes using BlenderKit environments and Sketchfab assets, recorded lab motion with four calibrated Orbbec Femto Mega cameras, and grouped 42 handpicked online clips with 30 author-recorded smartphone clips under “internet.” SAM 2 produced masked variants. The full release lists 568 videos and 3,289 questions. The October validation erratum gives **158 questions** and identifies a masked clip whose base recording falls outside validation. Annotations are CC BY 4.0. Videos retain their source terms. [Paper, appendices C and I](https://arxiv.org/html/2512.19526v1) · [Full release](https://huggingface.co/datasets/PaulineLi/QuantiPhy) · [Validation erratum](https://huggingface.co/datasets/PaulineLi/QuantiPhy-validation/blob/main/README.md)

**Zero overlap for existing corpora is UNVERIFIED.** Before training, compare candidate footage against both pinned releases using file hashes and sampled-frame perceptual matching across crops, resolutions and time offsets. Review near matches, including masked foregrounds. Exclude the entire parent recording on a match. Keep a manifest of source, seed, asset IDs, hashes and exclusions. Split generated data by scene family before templating. [Benchmark releases and variant conventions](https://huggingface.co/datasets/PaulineLi/QuantiPhy-validation/blob/main/README.md)

## Candidate sources

Official release documentation is used for requested legacy datasets. SI means metres and seconds. Dataset terms and generator licences are distinguished below.

| Name | URL | Licence | Quantities | Video? | Size |
|---|---|---|---|---|---|
| Kubric/MOVi-A | [Schema](https://github.com/google-research/kubric/blob/main/challenges/movi/README.md) | [Code Apache-2.0](https://github.com/google-research/kubric/blob/main/LICENSE), media UNVERIFIED | 3D boxes, positions, velocities, depth, camera parameters | Yes | ~10k clips, 24 frames each |
| CLEVRER | [Release README](https://data.csail.mit.edu/clevrer/README.txt) | CC0 | Position, velocity, angular velocity. SI scale UNVERIFIED | Yes | 20k clips, 10k train |
| Physion / Physion++ | [Original](https://physion-benchmark.github.io/) · [++ supplement](https://openreview.net/attachment?id=5Exz7eaBXH&name=supplementary_material) | Original UNVERIFIED, ++ MIT | Original contact outcomes. ++ per-frame positions, velocities, camera matrices, meshes | Yes | Original 16k train, ++ 2k train/property |
| PhysBench | [Card](https://huggingface.co/datasets/USC-PSI-Lab/PhysBench) · [Paper](https://arxiv.org/abs/2501.16411) | Apache-2.0 card | Physical-property and dynamics QA. Continuous SI tracks UNVERIFIED | Mixed | 10,002 entries |
| ThreeDWorld | [Simulator](https://github.com/threedworld-mit/tdw) | BSD-2-Clause code, assets UNVERIFIED | Transforms, rigid-body velocities, depth | Renderable | User-defined |
| PHYRE | [Simulator and tasks](https://github.com/facebookresearch/phyre) | Apache-2.0 | 2D puzzle states and contact outcomes. SI scale UNVERIFIED | Rollouts | 5k tasks across two tiers |
| KITTI Tracking | [Tracks](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) · [Terms](https://www.cvlibs.net/datasets/kitti/) | CC BY-NC-SA 3.0 | LiDAR-labelled 3D box tracklets | Sequences | 21 train, 29 test |
| nuScenes | [Release](https://nuscenes.org/) · [Schema](https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/schema_nuscenes.md) | Noncommercial terms | Global box centres and dimensions in metres, camera calibration | Sequences | 1k × 20 s |
| Waymo Perception | [Release](https://waymo.com/open/about/) · [Terms](https://waymo.com/open/terms/) | Waymo noncommercial, includes tuned weights | Tracked 3D boxes, LiDAR, camera calibration, ego pose | Sequences | 2,030 segments, 1,200 with high-quality LiDAR labels |
| VSI-Bench | [Card](https://huggingface.co/datasets/nyu-visionx/VSI-Bench) | Apache-2.0 card, upstream scan terms | Object size, room area, distance | Yes | 5,130 QA, 288 videos |
| SpatialVLM | [Paper](https://arxiv.org/abs/2401.12168) | Public training release/licence UNVERIFIED | Inferred metric size and distance | Images | 2B QA, 10M images |
| SpatialRGPT | [Data](https://huggingface.co/datasets/a8cheng/OpenSpatialDataset) · [Paper](https://openreview.net/pdf?id=JKEIYQUSUc) | Data UNVERIFIED | Estimated metric depth and camera calibration | Images | ~1M filtered images |
| Open3D-VQA | [Project](https://github.com/EmbodiedCity/Open3D-VQA.code) · [Card](https://huggingface.co/datasets/EmbodiedCity/Open3DVQA) | Apache-2.0 card | Aerial spatial relations, continuous SI targets UNVERIFIED | Images/point clouds | 89k QA |
| SPAR-7M | [Card](https://huggingface.co/datasets/jasonzhango/SPAR-7M) | MIT annotations, source-specific media terms | RGBD version includes depth, intrinsics, poses | Mixed, obtain source RGB | >7M QA, >4,500 scenes |

## Generation recipe

Adapt the [MuJoCo rendering notebook](https://github.com/google-deepmind/mujoco/blob/main/python/tutorial.ipynb), [Kubric Blender/PyBullet example](https://github.com/google-research/kubric/blob/main/examples/helloworld.py), or [PyBullet camera example](https://github.com/bulletphysics/bullet3/blob/master/examples/pybullet/examples/getCameraImageTest.py). Sample a visible reference and independently vary target size, speed, acceleration and camera angle. Declare SI units, log dimensions, timestamps, camera depth and world-frame centre velocity at exposure. For exact acceleration, use prescribed constant-acceleration segments away from impacts. Example prompt for a static prior: “The blue cube is 0.20 m wide. How fast is the red ball at 1.0 s in m/s?” Answer with the logged speed magnitude. Reverse the task for a dynamic prior: give the ball’s speed and ask for the cube’s width. Supply camera distances for depth-varying scenes. Balance static/dynamic priors and planar/depth-changing motion, 750 examples per category. [Question schema](https://huggingface.co/datasets/PaulineLi/QuantiPhy-validation)

## Ranked experiments

Effects and single-H100 budgets are **UNVERIFIED estimates**. Assume 16 frames, one epoch, 4B LoRA, 0.1–0.4 training examples/s, CPU rendering excluded. Proposed licence for new primitive-only renders and labels: CC BY 4.0. Evaluate paired macro-MRA by category and bootstrap by parent video. Shared inputs: [Apache-2.0 checkpoint](https://huggingface.co/MirroS-Lab/Code-as-World-VL-4B), [validation terms](https://huggingface.co/datasets/PaulineLi/QuantiPhy-validation), [MIT evaluator](https://github.com/Paulineli/QuantiPhy).

1. **Audit the gain.** Score the base and existing adapter on separate newly rendered, held-out families. Expect a smaller gap if leakage drove the gain. **0.5–2 h**. [MuJoCo, Apache-2.0](https://github.com/google-deepmind/mujoco), original renders.
2. **Train on 3,000 independent scenes.** Reset LoRA and supervise one scalar per scene. Expect improved scale and speed estimates. **3–10 h**. [MuJoCo, Apache-2.0](https://github.com/google-deepmind/mujoco), original renders.
3. **Test renderer transfer at fixed volume.** Replace 750 generated examples with screened Physion++ training clips. Verify distance units first. Expect better transfer on cluttered motion. **3–10 h**. [Physion++, MIT](https://openreview.net/attachment?id=5Exz7eaBXH&name=supplementary_material), same MuJoCo generator.
