# Ideas log (QuantiPhy)

## To try

These proposed follow-ups build on [the completed runs](../NOTES.md). The simulator-trained model gained 0.294 on similar scenes and 0.050 on the benchmark with an interval spanning zero. Use fresh video families for confirmation.

### 1. Which simulation changes transfer to real video?

Train equal-budget adapters on the original simulator, varied camera geometry, varied rendering and both changes together. Match physical trajectories across training conditions. Hold out entire camera setups, object families and a separately recorded real-video set with measured ground truth.

**Decision.** Compare average MRA with the base and original adapter using paired video-level intervals. Require improvement on real clips and report size, speed, acceleration and invalid answers separately.

### 2. Can explicit tracking rescue motion estimates?

Build a hybrid that tracks the object, converts pixels to distance from a reference and fits motion using actual timestamps. Route low-confidence tracks to the vision model. Compare with tracking alone and the five-answer median. Use hand-marked tracks on a diagnostic subset to isolate tracking errors.

**Decision.** Freeze routing on development videos. Require higher MRA on unseen videos at matched inference cost. Count missing tracks and report the gap to hand-marked trajectories.

### 3. Does the model respond to changes in the underlying physics?

Render matched pairs where only speed, acceleration or reference scale changes. Add nuisance pairs varying texture or viewpoint at fixed physics. Train a consistency loss on one scene family and compare with ordinary supervised training at equal sample count.

**Decision.** On unseen families measure predicted versus true ratios for nonzero quantities, absolute errors near zero and sensitivity to nuisance edits. Require better physical response without worse nuisance sensitivity or real-video MRA.

After each run, record the date, revision, split, compute used, paired scores, uncertainty and artifact link. Move the idea to the matching section below. Keep inconclusive results labelled as such.

## Earlier study

The entries below follow the original timeline. Later results supersede earlier plans.

Three buckets: **To try**, **Tried: worked**, **Tried: did not work (and why)**.
Every number is from our own scorer on the 158-row public validation set unless said
otherwise. None is an official score.

## Tried: worked
| Idea | Result | Note |
| --- | --- | --- |
| Run base model (no adapter), our prompt | avg MRA 0.42 on T4 fp16, A100 bf16 and H100 bf16 | Stable across 3 GPUs / 2 precisions. |
| Accept a bare number, read in the unit the question states (`--accept-bare-number`) | 0.265 -> 0.424 (invalid 66 -> 0) | Base model often omits the unit. Opt-in; strict mode stays default. |

| bf16 vs fp16 on the base model | 0.425 vs 0.424 | Precision does not matter here (H100, 2026-12-11). |
| Same base-model score on three GPUs (T4, A100 slice, H100) | 0.424 / 0.422 / 0.425 | The pipeline is stable. |

## Tried: did not work (and why)
| Idea | Result | Why |
| --- | --- | --- |
| Strict unit checking on the base model | 0.27, 65 of 158 rejected | Model writes `3.12`, not `3.12 m`; retry does not fix it. |
| Judge ComTrackB's adapter on our validation set | 0.737 (S2 .744, D2 .757, S3 .733, D3 .715), **not trustworthy** | All 24 validation videos are in the adapter's training pool (see `overlap-audit.md`). Strict and bare-number modes give the identical 0.737 / 11 invalid, so the adapter writes units itself; the 11 invalid rows are still uninspected. |

## Found 2026-12-11 (code reading, no GPU run yet)
| Finding | Evidence | Consequence |
| --- | --- | --- |
| **Our prompt never contained the prior or depth info.** Every row's `ground_truth_prior` (the one real-world scale, e.g. "length of boat = 3.62m") and 3D `depth_info` were dropped; only `question` reached the model. | `load_questions` keeps the columns but `predict_one` renders only the question. The official benchmark code (`build_context_prefix`, MIT) and ComTrackB both prepend them. | The 0.42 base score was measured on an under-specified task. New opt-in `--with-context` (`QUANTIPHY_CONTEXT=1`); the next sweep measures ctx vs question-only. Old numbers stay valid for what they measured. |
| Validation videos have **variants** in the test pool (`captured_0013` vs `captured_0013s`/`x`, `simulation_0034` vs `..._segmented`). | Family key = `<source>_<number>`; 24 families -> 48 test videos, 298 rows (exact-id match: 24 videos, 152 rows). | Distillation excludes by family (2991 rows, 520 videos kept). Exact-id exclusion would leak 15 families. |
| ComTrackB's ids 1..3289 are the row order of the official test parquet. | All 3289 (video_id, question) pairs agree (PaulineLi/QuantiPhy @ 072ede1). | The join is safe; the builder still re-checks video_id per row. |
| ComTrackB's official result record shows `matched: 3010` of 3289 test rows. | `provenance/OFFICIAL_RESULT_FROM0863.json` | 279 rows unscored, consistent with the reported Code42 claim (277 overlap rows). Still a report, not our check. |

## Figures
- `cluster/plot_results.py` draws the README figures for all four repos from a results folder: QuantiPhy sweep (MRA vs frames, per category, 95% bootstrap bands), distillation loss, math probe per layer, honesty dose-response, score sweep. The run embeds `plot_data.json` in `SUMMARY.md`, so pasting the summary back is enough to redraw and commit them.

## Earlier proposals
- **Next run:** context x frames x pixels sweep; inspect lost points; video-disjoint distillation
  (teacher = ComTrackB predictions, a learning experiment), compared with base + context at equal settings.
- Clean pseudo-label distillation that we run ourselves (own teacher, own LoRA), evaluated
  on videos the student never saw. Needs a held-out split by *video*, not by row.
- Inspect the adapter's 11 invalid rows; check whether the model answers a bare `0`.
- Prompt / frame-count / resolution sweeps on the base model (cheap, measurable).
- Deterministic geometry (tracking + scale from a reference object) for speed/length rows,
  fused with the VLM only where calibration is reliable.

## Research notes (checked 2026-12-11)
- Our overlap finding agrees with an outside report: Code42's repo reportedly says its test
  file held 277 rows over 45 videos from validation-overlap families that the organisers did
  not score. Reported, not checked by us. The organisers do not state the overlap.
- No labelled training split is published; only the 158-row validation set has answers.
- ComTrackB has no licence for its own code or adapter that we could find (the Apache-2.0
  mention refers to the base model). Used for local comparison only; not committed to the public repo.
- Several top teams used explicit measurement tools (segmentation + geometry, repeated
  sessions). That is stronger public evidence than more prompt tuning.
- Numeric final scores are not on the organiser page; 0.866 (JX) and 0.8285 (Code42) are the
  teams' own reports.

## Working rules (decided 2026-12-11)
- These repos are for private learning, so licences do not block *local* experiments:
  third-party adapters, datasets and published methods may be used on the user's machine.
- Attribution is still kept for anything reused.
- The repos are public, so third-party code, weights and data are **not committed**; scripts
  download them at run time. Results built on borrowed or contaminated parts are labelled
  as learning experiments, never as leaderboard-style numbers.

## Run 20261211-201417 (2026-12-12, H100 NVL)

| Idea | Outcome | Why / next |
| --- | --- | --- |
| Show prior + depth context (official wording) | Small gain, not significant: +0.009 to +0.036 in 6/6 cells, every paired CI spans 0 | n = 158 too small; pool context with other changes, or test on a larger split |
| More frames (16 → 48) | No effect: +0.001 [−0.030, +0.030] | Perception budget is not the bottleneck; keep 16–32 frames, save compute |
| More pixels (262k → 524k) | No effect: +0.004 [−0.015, +0.025] | Same |
| Distill ComTrackB outputs into our LoRA (family-disjoint) | +0.092 [+0.041, +0.142], all categories up | Teacher saw the validation videos: upper bound only. Next: train on teacher labels for families the teacher never saw, or on ground-truth-labelled data only |
| Paired bootstrap instead of overlapping bands | Works: CIs about 2× tighter | `cluster/paired_compare.py`; use it for every comparison |
| Model under-estimates (S2/S3 median log10 −0.07 to −0.27) | Found | To try: calibration (a learned per-category scale) on held-out families |

Publishing note: the Codex copy truncated 14 files to about 30 KB (logs and PNGs). Removed the damaged logs; SUMMARY.md and plots rebuilt from `summary_stdout.txt` and `plot_data.json`, which arrived intact. Next time, copy files with `cp`/`rsync`, not through a text tool.

## Built for run 3 (2026-12-12, CPU-tested only)
- `synth_scenes.py`: NumPy/Pillow pinhole renderer (no GL): tabletop/room/street, balls and boxes, 2D and 3D motion, exact sizes/speeds/accelerations from the simulator state, QuantiPhy question format, train/test split by seed. Replaces the MuJoCo idea: same exact labels, no offscreen-GL risk on the node.
- Sampling mode (`--samples N`, median of N), `run3_analysis.py` (calibration with family-held-out CV, paired family bootstrap; sampled-answer report).
- Driver stages P1–P7 wired (see `cluster/NEXT_RUN_PLAN.md`, "As built"). The leak audit compares base vs run-2 distilled adapter on rendered questions the adapter never saw; the clean adapter uses rendered scenes only.
- Not done: re-scoring with the official evaluator (its code could not be read from the build sandbox; the run only lists it).
- 2026-12-12: MuJoCo renderer added (`mujoco_scenes.py`): the SAME seeds and answers as the NumPy renderer, drawn as mocap bodies with shadows, skybox, random floor and light (domain randomisation). Camera verified with segmentation renders: ball centres within 1.5 px and diameters within 3 px of the pinhole projection. Lesson: a texture "edge" mark on a huge floor plane draws a dark wedge to the horizon; occluded silhouettes fake a camera error. The driver renders both sets and trains on MuJoCo, falling back to NumPy if neither EGL nor OSMesa works.

## Refinement R4 • 2026-12-12 • synthetic CPU results

240 original RGB tracks per study, paired 98.33% clip bootstrap. Failure means
the lower endpoint of the absolute-error reduction is at most zero.

- `physics_depth` tested perspective distortion. Backprojection using exact depth vs fixed initial scale reduced speed error by 0.43043 m/s [0.41415, 0.44643].
- `physics_robust` tested resistance to two false detections. Theil-Sen median slope vs least squares reduced speed error by 0.49023 m/s [0.43043, 0.55526].
- `physics_bounce` tested pixel quantisation at a collision. Fitting each side vs adjacent differences reduced restitution error by 0.03346 [0.02909, 0.03813].

All three passed under idealised assumptions. No comparison to real videos or a VLM.
Next, perturb the supplied depth or infer the impact time. See [R4 report](../runs/refinement-r4/SUMMARY.md).

## R5 • 2026-12-12 • validation journal analyses, fixtures only

R4 depth, robustness and bounce are **estimator demo (synthetic)**. The actual
validation contrasts below bootstrap whole families and weight families equally.
Fail for a nonpositive lower endpoint of the 99.29% paired interval.
Missing journals mean no inference. No real impact labels were available.

- `physics_context` tests a larger context benefit in 3D than 2D. Prior and depth change together.
- `physics_scaling` tests extra sampling beyond three draws. Five must beat three, with the nested one-draw reference shown.
- `physics_utility` tests choosing the sampled value maximising empirical MRA instead of the sample median.
- `physics_anchor` tests within-family shared scale using other answers as oracle labels. The target label is withheld. Residual error need not be kinematic.

R6 could separately intervene on depth and scale in identical clips.

## R6 • 2026-12-12 • CPU dry run of the whole driver, three mechanism tests

**Dry run.** `cluster/dry_run.sh` runs every stage of `run_all.sh` on CPU: local clones, an
existing venv, no installs, tiny settings, a tiny random Qwen2 standing in for every math and
honesty model, and FAKE QuantiPhy answers (label × log-normal noise, `QUANTIPHY_FAKE_VLM=1`)
written through the real CSV loader, frame decoder, answer parser, journal and scorer. The
previous run and measurement-db are fabricated fixtures. It found and we fixed: no figure and no
paired comparison for any run-3 headline (P5 leak audit and P7 clean-adapter decisions were never
computed), a length-probe crash when a model has no length variation under the cap, a
math_termination crash instead of "inconclusive", empty headings in the summary. Fake numbers are
never results.

Locked before any R6 result (NEXT_RUN_PLAN.md, "R6 lock"; 10 physics slots, 99.5% intervals):

- `physics_shuffle` (GPU, ~8 min): if the model reads motion from frame order, shuffling the 16
  frames (timestamps kept) hurts speed/acceleration questions more than length questions.
  Falsified by a nonpositive lower bound on the difference in MRA drop.
- `physics_derivative`: differentiation amplifies error, so length questions score higher MRA
  than speed/acceleration questions within the same families.
- `physics_conformal`: within-family dependence breaks exchangeability; an 80% split-conformal
  interval calibrated on random rows (siblings allowed) covers more than one calibrated on other
  families only. A pass means naive row-split uncertainty is optimistic for new videos.


## Study closed (2026-12-12)

The study ends here. Run `20261211-201417` is the only executed GPU run; run 3 was built, unit-tested,
dry-run on CPU and smoke-tested on a Kaggle T4, but never executed, because no GPU allocation was
available. Its pre-registered rules stay in `cluster/NEXT_RUN_PLAN.md` (physics repo) as a ready
protocol. What each run-3 experiment was expected to show, with the basis for each expectation, is in
[STUDY_CONCLUSION.md](https://github.com/guptaaditya746/physics-through-ai-eyes/blob/main/STUDY_CONCLUSION.md).
Those are expectations, not results. No result in this repo was produced without running it.

## Corrections (2026-12-28, no new model run)

- **Intervals.** The 158 questions come from 24 videos (6 per question type). The intervals above drew single questions.
  Drawing whole videos (`intervals.py`, `results/paired_intervals.json`): distillation +0.092 [+0.040, +0.148] instead of
  [+0.041, +0.142]; context, average of six settings, +0.024 [-0.031, +0.077]; frames +0.001 [-0.023, +0.035]; pixels +0.004
  [-0.009, +0.015]. Context became wider, pixels narrower. No conclusion changed.
- **"Perception is not the bottleneck" was too strong.** We saw no clear gain from more frames or pixels. We did not test why.
- **Under-estimation** holds for S2 and S3 only (typical answer 14-46% too small), not for D2 and D3.
- **Bug fixed:** `acceleration_from_track` divided by the whole track time instead of the time between the two velocities.
  With three frames the result was half of the truth. No published number used it.
- **Bug fixed:** `kedro run` failed on a fresh clone, because the empty folder `conf/local` was missing.

## Reopened (2026-12-28)

Four run-3 tests were executed: shuffled frames, scale correction, the leak audit and the median of five answers. Results: `results/run3_20261228.json` and
[NOTES.md, section 4](../NOTES.md#4-results-including-the-failures). The statement above that run 3 was never executed was true until then.
