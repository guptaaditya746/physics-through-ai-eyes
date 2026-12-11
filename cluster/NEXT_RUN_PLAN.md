# Plan for the next big overnight run

One driver (`cluster/run_all.sh`), one allocation, stages in order from safest to riskiest.
A failed stage is logged and skipped; `ONLY=stage,stage` re-runs a subset.
All times are guesses unless marked *measured*.

Allocation: 1 GPU with >= 80 GB (last time: an H100 NVL, 96 GB), 16 CPUs, 128 GB RAM, 24 h.
Preflight must also print free disk (about 100 GB of new model downloads are expected).

## What the last run taught us (measured)
- Physics base model: 0.42 average MRA; stable across T4 / A100 / H100 and bf16 / fp16. About 8 min per run.
- Math generation approach: constant `True` (0 or 1 of 8 problems finished in time). Needs replacing.
- honest-ai failed on a Triton/gcc kernel compile, now worked around (`kernels` removed). Not yet re-run.

## To build BEFORE the run (CPU only, can be done and unit-tested in advance)
1. **physics: more inference flags.** `inference_cli` has no `--frames` / `--max-pixels`
   option. Add both (defaults unchanged) and pass them through `run_validation.py`.
2. **physics: invalid-row inspector.** Small script that lists rows with a blank/zero/rejected
   prediction (journal + score) so we can see *why* the adapter and base model lose points.
3. **physics: video-disjoint distillation set.** Join ComTrackB's published frozen predictions
   (ids 1..3289) with the public test-input CSV to get (video, question, pseudo-label), then
   **drop every row whose video appears in the validation set** (all 24 validation videos are
   in that pool). Train a LoRA on the rest with our own `training.py`, evaluate on the 158
   validation rows. A learning experiment: the teacher is ComTrackB's output, not ground truth.
   `training.py` has never run: first a 20-step smoke test, then the full epoch.
4. **math: forward-pass probe.** Data: `aimo-interp/train-main-v2` (columns `model_id`,
   `reasoning_effort`, `problem`, `is_robust`, `max_drop`; 94 rows, 36 problems, 80 labelled).
   - extractor: one forward pass per prompt, final-token hidden state from every layer,
     plus simple entropy/length features; cache to disk;
   - probe: ridge/logistic on a few layers, **cross-validated grouped by problem** (36 groups),
     compare with the majority-class rate (about 74% robust) and report AUC with a bootstrap interval;
   - report extraction seconds per prompt to project against the 3600 s whole-run cap;
   - start with the four small models; add `gpt-oss-120b` only if disk and time allow.
5. **honest-ai: depth-wise arm.** Add an arm that composes several `CAA` controls at
   different layers with Gaussian-shaped multipliers (idea from arXiv 2512.07667, written
   from the paper). Keep existing arms. Re-run the baseline first to confirm the fix works.
6. **driver:** new stages below, `summarize()` sections for each, and an early `df -h` check.

## Stage order and rough time
| # | stage | purpose | est. |
|---|---|---|---|
| 1 | preflight, clone, envs (cached), unit tests | health check | 5-20 min |
| 2 | score_sweep | predictor baseline (already works) | 1 min |
| 3 | physics_invalid_rows | explain the lost points | 2 min |
| 4 | physics_sweep | base model, bare numbers: frames {16, 32, 48} x max_pixels {262144, 524288} | ~50 min |
| 5 | math_prefetch | download the four small models | 10-40 min |
| 6 | math_probe | extract features, grouped-CV probe, timing | 30-90 min |
| 7 | honest_small | 1.5B: baseline, persona arms, CAA sweeps, depth-wise arm | 20-40 min |
| 8 | honest_main | 7B, same arms | 1-3 h |
| 9 | physics_distill_smoke | 20 training steps, check loss moves | 10 min |
| 10 | physics_distill_train | one epoch on the video-disjoint set, then validate | 2-4 h |
| 11 | summarize | `SUMMARY.md` + tarball | 1 min |

Total: roughly 6-11 h. Training goes last because it is the riskiest and longest.

## Success criteria (decide before looking at numbers)
- physics sweep: any setting that beats 0.425 by more than run-to-run noise (fp16 vs bf16
  differed by 0.001, so call anything under 0.01 noise).
- distillation: video-disjoint validation MRA above the base 0.425 is a real gain;
  near 0.74 would be surprising and worth checking for leakage again.
- math probe: grouped-CV AUC clearly above 0.5 (interval excludes 0.5), else record "did not work".
- honest-ai: report honesty gain and capability regression per arm; all numbers are on stand-in
  tasks (TruthfulQA, ARC-Easy), so they compare methods, not leaderboard scores.

## Not planned
- Submissions to any competition (all four are closed).
- LICENSE files (the repos are for private learning; third-party code/weights/data are
  downloaded at run time and never committed).
