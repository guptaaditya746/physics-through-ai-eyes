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

## Status of the pre-run items (built 2026-12-11, CPU unit tests only)
| # | item | where | tested on CPU | NOT tested until the GPU run |
| --- | --- | --- | --- | --- |
| 1 | `--frames`, `--max-pixels`, and new `--with-context` | `inference_cli.py`, `model_inference.py`, `run_validation.py` (`QUANTIPHY_FRAMES`, `QUANTIPHY_MAX_PIXELS`, `QUANTIPHY_CONTEXT`) | flags parse, defaults = recipe, values reach the video loader and the prompt (mocked model) | real decoding at 48 frames / 524288 px; token length stays under the 16384 cap |
| 2 | invalid-row inspector | `python -m physics_through_ai_eyes.inspect_rows RUN_DIR...` | synthetic runs and the real validation CSV with a fake journal | the real journals from 20261211-000427 |
| 3 | video-disjoint distillation set + training changes | `distill_set.py`; `training.py` (`--max-steps`, `--with-context`, loss log, skip bad videos, adapter-changed check) | join, family exclusion, contract checks on the real downloaded files (2991 rows kept); step and loss helpers | **`training.py` has never run.** Memory, speed, loss behaviour, and the saved adapter are all unknown |
| 4 | math forward-pass probe | `scripts/extract_features.py`, `scripts/run_probe.py`, `probe.py` | probe on synthetic data, an end-to-end run on the real parquet with random features (5 min on 4 CPUs) | hidden-state extraction on all four models; offline loading of Olmo/Skywork/DeepSeek |
| 5 | depth-wise CAA arm | `methods.py` (`caa_depthwise`), `run_paired.py` | layer schedule shape, arm wiring errors | whether the toolkit really composes five CAA controls; whether the honest-ai fix works (`honest_check` tests it first) |
| 6 | driver | `cluster/run_all.sh` | `bash -n`; dry runs of `summarize` and `physics_invalid_rows` with all other stages skipped | every GPU stage |

### Found while building (changes the plan)
- **The model was never shown the scale reference.** Every QuantiPhy row has `ground_truth_prior`
  (e.g. "length of boat = 3.62m") and 3D rows have `depth_info`; both are public inputs, and the
  official benchmark code and ComTrackB put them before the question. Our prompt used the question
  only, so the 0.42 baseline answered size/speed questions with no scale. New opt-in flag
  `--with-context` (official wording, MIT, credited). The sweep now has a context axis.
- **Exact-video exclusion is not enough.** Validation video `captured_0013` has test variants
  `captured_0013s` / `captured_0013x`; `simulation_0034_segmented` has `simulation_0034`. Excluding by
  family drops 298 rows / 48 videos (exact id: 152 / 24). Default is family. 2991 rows / 520 videos remain.
- **ComTrackB ids = row order of the official test parquet** (checked: all 3289 video_id + question pairs agree).
  The builder re-checks video_id on every row.
- **Math probe statistics.** Pooled out-of-fold AUC in small grouped CV is biased: one-hot model_id alone
  scores 0.32 on the real labels, and its own permutation null averages 0.44. A row-level label shuffle
  was anti-conservative on random hidden states (labels are correlated within a problem). The probe now
  judges each feature set against its own null; for hidden states the null gives every problem another
  problem's hidden state and keeps labels and metadata fixed.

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

## Stage order and rough time (as built in `run_all.sh`)
| # | stage | purpose | limit | est. |
|---|---|---|---|---|
| 1 | preflight, clone, env_qp, unit_tests | health check; free-disk warning under 120 GB | 1+1+3+1 h | 5-20 min |
| 2 | score_sweep | predictor baseline (already works) | 1 h | 1 min |
| 3 | physics_invalid_rows | inspect the last run's journals (copied, not edited) | 1 h | 1 min |
| 4 | physics_sweep | base model, bare numbers: context {q, ctx} x frames {16, 32, 48} x max_pixels {262144, 524288} = 12 runs, `ctx:32:262144` first | 5 h | 1.5-3 h |
| 5 | math_prefetch | train-main-v2 (pinned) + four small models (~55 GB) | 2 h | 10-40 min |
| 6 | math_probe | one forward pass per problem per model (offline), grouped-CV probe, timing | 4 h | 20-60 min |
| 7 | env_honest, honest_check | baseline only, 20 items: does the kernel fix work? | 3+1 h | 10-20 min |
| 8 | honest_small | 1.5B: baseline, prompt, 3 persona, CAA x{2,4,6}, depth-wise x{2,4} | 3 h | 30-60 min |
| 9 | honest_main | 7B, same arms | 5 h | 1-3 h |
| 10 | distill_data | test parquet + 568 test videos (~530 MB, pinned) + teacher file (pinned, checksummed); build set | 2 h | 5-15 min |
| 11 | distill_smoke | 20 optimizer steps (160 rows), must stay finite and change the adapter | 1 h | 10-20 min |
| 12 | distill_train | one epoch, 374 optimizer steps, only if the smoke test passed | 7 h | 3-5 h (ComTrackB: 2.8 h for 3289 rows with cached frames) |
| 13 | distill_eval | validation with the adapter, same settings as sweep row `ctx:32:262144` | 1 h | 10 min |
| 14 | physics_invalid_rows_new, summarize | inspection of new runs, `SUMMARY.md` + tarball | 1 h | 2 min |

Total: roughly 8-14 h of the 24 h allocation. Training goes last because it is the riskiest and longest.

## Success criteria (decide before looking at numbers)
- physics sweep: any setting that beats 0.425 by more than run-to-run noise (fp16 vs bf16
  differed by 0.001, so call anything under 0.01 noise). Report the context effect separately
  (`ctx` vs `q` at equal frames/pixels): that is a prompt fix, not a tuning result.
- distillation: compare with the base model at the SAME settings (`sweep_ctx_f32_p262144`), not
  with 0.425, because the student is trained and evaluated with context. Above that by > 0.01 is a
  gain; near 0.74 would be surprising and worth checking for leakage again.
- math probe (revised 2026-12-11, before any real numbers): the pre-registered headline (reader
  Qwen3.5-4B, middle layer + metadata) "worked" if its permutation p < 0.05 against the
  problem-shuffled null; else record "did not work". The bootstrap interval is reported but not
  used as the test, because pooled grouped-CV AUC is biased (see "Found while building").
- honest-ai: report honesty gain and capability regression per arm; all numbers are on stand-in
  tasks (TruthfulQA, ARC-Easy), so they compare methods, not leaderboard scores.

## Not planned
- Submissions to any competition (all four are closed).
- LICENSE files (the repos are for private learning; third-party code/weights/data are
  downloaded at run time and never committed).
