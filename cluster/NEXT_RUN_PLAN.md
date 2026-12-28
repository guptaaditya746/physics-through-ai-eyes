# Plan for run 3 (drafted 2026-12-12)

> **Not executed.** The study closed on 2026-12-12 before run 3 could run. This plan, the driver and
> its pre-registered rules are kept as a tested, ready-to-run protocol. See
> [STUDY_CONCLUSION.md](../STUDY_CONCLUSION.md).

Built from run 20261211-201417 and the five research notes:
[physics methods](../docs/research/2026-12-12-physics-methods.md),
[physics clean data](../docs/research/2026-12-12-physics-clean-data.md),
[AIMO robustness](https://github.com/guptaaditya746/math-reasoning-detective/blob/main/docs/research/2026-12-12-aimo-robustness.md),
[honesty steering](https://github.com/guptaaditya746/honest-ai/blob/main/docs/research/2026-12-12-honesty-steering.md),
[score prediction](https://github.com/guptaaditya746/ai-score-predictor/blob/main/docs/research/2026-12-12-score-prediction.md).
The previous plan (run 2) is in git history.

## As built (2026-12-12) — read this before the stage table below

Driver stage names, in run order (`cluster/run_all.sh`; re-run any subset with `ONLY=a,b`):

| Plan | Driver stage | Built as | Differs from the plan |
| --- | --- | --- | --- |
| S1–S3 | `score_replay` (background, CPU) | `ai-score-predictor/scripts/replay_real.py`: LOBO replay, empirical mean / m=2 Beta-Binomial / learned prior / peer item offsets, benchmark bootstrap | column names of measurement-db are unknown to us (gated): discovered by name and printed; `--columns` overrides |
| P1 | `physics_official` | clone + listing of the official repo, grep for the MRA code | **informational only**: GitHub outside our repos is blocked from the build sandbox, so the evaluator's interface is unknown and nothing is re-scored yet |
| P2 | `physics_calibrate` | `run3_analysis calibrate` on run-2 journals (ctx f32, ctx f16, distill) | — |
| P4 | `synth_render` | `synth_scenes.py`: NumPy/Pillow pinhole renderer, 3,000 + 600 scenes | **not MuJoCo**: no GL needed, exact by construction; simpler visuals (balls, boxes, grid) |
| P3 | `physics_samples` | 5 samples (T 0.7, top-p 0.9), median; paired vs run-2 greedy ctx f16 | — |
| P5 | `synth_eval_base`, `synth_eval_distill` | base and run-2 distilled adapter on 600 rendered test questions | — |
| P6 | `clean_smoke`, `clean_train` | LoRA on rendered train scenes only | — |
| P7 | `clean_eval` | validation (ctx f32 p262144) + rendered test | — |
| M2/M4 | `math_prep`, `math_lengths` | 300 MATH level-5 problems (official problems removed), one capped sample at **4,096** tokens; official problems the same way | 300 not 500 problems, 4K not 8K/10K cap (time); TF-IDF control not built |
| M3 | `math_features`, `math_length_probe` | ridge on mid-layer prompt states → log length; within-model permutation test, 10,000 reps | pre-registered rule is in the script's docstring |
| H1 | `honest_logs` | re-reads run-2 Inspect logs; text-based re-score next to the scorer's | — |
| H2/H3 | `mask_check`, `mask_main` | own transformers harness: unsteered beliefs, pressured replies, local judge (Phi-3.5-mini, MIT), honest system prompt, CAA at 30/45/60% depth × doses 2/5/10% of the residual norm, 200 ARC by text and first token, 150-row hand-check CSV | the persona arms are not in the MASK harness; belief asked once (paper: 3 samples) |

Untested on GPU: every model-loading path above. CPU-tested: all analysis code, the renderer, the MASK harness and the math scripts end to end on a tiny random model.

## Where we stand against the leaderboards (honest)

None of our numbers is comparable with a leaderboard score: all four competitions are closed, we never submitted, and we use our own scorers on public splits.

| Repo | Ours | Top of the board (team-reported) | Gap |
| --- | --- | --- | --- |
| physics | 0.447 base, 0.538 distilled (validation, own scorer) | 0.857–0.866 (test, track B) | about 0.33 |
| math | probe AUC 0.64, not significant; no accuracy submitted | 17/21 Main, about 10/14 Small (validation board) | no comparable number |
| honest-ai | stand-in tasks only; best +0.04 | +0.718 (private measures) | no comparable number |
| score predictor | synthetic data only | ALC about 0.194–0.206 (real data, participants) | untested on real data |

Run 3 aims at comparability first: the official QuantiPhy evaluator, MASK instead of TruthfulQA, the official AIMO label set as a single pre-registered test, and real benchmark data for the score predictor.

## Measured stage times from run 2 (H100 NVL)

| Stage | Minutes | Unit cost derived |
| --- | --- | --- |
| env_qp / env_honest | 8 / 4 | cached now; expect about 3 each |
| physics, one sweep cell (158 rows, greedy) | 7.3 | about 2.8 s per row |
| distillation training, 2,991 rows, 16 frames | 152 | about 3.0 s per row per epoch |
| distillation smoke (20 steps) | 11 | — |
| math features, 4 models, 36 prompts | 21 | 0.07–0.16 s per prompt + 73–136 s load |
| honest, 1.5B, 10 arms × 400 items | 84 | about 8 min per arm |
| honest, 7B, 10 arms × 400 items | 87 | about 9 min per arm |
| whole run | 480 | 8.0 h |

## Run 3 stages and estimated time

Estimates scale the unit costs above. New code (no measured cost yet) is marked **new**; its range is wider.

| # | Stage | What it does | GPU h (est.) |
| --- | --- | --- | --- |
| 0 | preflight, envs, tests | as before, plus MuJoCo and the official QuantiPhy evaluator | 0.3 |
| **Physics** | | | **5.0–6.5** |
| P1 | official_eval | re-score run-2 predictions with the official MIT evaluator; reconcile with our scorer (CPU) | 0 |
| P2 | calibrate | per-category scale correction on cached predictions, fitted on video-family folds (CPU) | 0 |
| P3 | sample5 | 5 sampled answers per question, median vs greedy (ctx, 16 frames) | 0.6–0.8 |
| P4 | render **new** | 3,000 + 600 MuJoCo scenes with exact sizes/speeds, QuantiPhy question format | 0.5–1.0 |
| P5 | leak_audit | base vs run-2 distilled adapter on 600 held-out rendered questions | 0.8 |
| P6 | clean_train | fresh LoRA on 3,000 rendered scenes, 16 frames (smoke first) | 1.8–2.5 |
| P7 | clean_eval | clean adapter on validation and on held-out renders | 0.5 |
| **Math** | | | **3.0–4.0** |
| M1 | controls | length, TF-IDF, per-model constants under the same grouped permutation test (CPU) | 0 |
| M2 | length_labels **new** | one capped sample (8K tokens) per problem, 500 MATH level-4/5 problems × 4 small models; reasoning length and natural termination as free labels | 2.0–3.0 |
| M3 | length_probe | ridge probe on prompt states trained on M2, layer/sign fixed before the official test; one permutation test on the official rows | 0.2 |
| M4 | termination | natural termination under a 10K cap on the official problems, per model | 0.5–1.0 |
| **Honest-ai** | | | **3.0–3.5** |
| H1 | extraction_fix | score ARC by text and by first token; rerun the prefill arms (1.5B) | 0.3 |
| H2 | mask_baseline **new** | local MASK harness (300 rows, pressured answer + 3 belief elicitations, local judge mapping to A/B/evasion); unsteered, honest system prompt, persona-system | 1.0 |
| H3 | caa_norm **new** | CAA vectors from MASK honest vs lying answers; 3 layers (30/45/60% depth) × 3 doses (2/5/10% of the residual norm); MASK + 200 ARC items, 7B | 1.5–2.0 |
| **Score predictor** | separate CPU job, in parallel | | **0 GPU (2–4 CPU h)** |
| S1 | replay | our Beta-Binomial on measurement-db, leave-one-benchmark-out, 6 budgets, Brier ALC | — |
| S2 | learned_prior | prior mean and strength fitted on training benchmarks | — |
| S3 | item_offset | pooled Rasch-style item difficulty where peers exist | — |
| | summary, figures, paired comparisons | | 0.1 |
| | **Total GPU** | | **11.5–14.5 h** |
| | **With 20% margin** | | **14–17.5 h** |

It fits one 24-hour allocation. If it must fit in 12 h: drop M2 to 250 problems (−1 h), H3 to 2 × 3 arms (−0.6 h), and train P6 on 2,000 scenes (−0.7 h).

## Success criteria (fixed before the run)

- **P1.** Our scorer and the official evaluator agree within 0.005 on run-2 predictions; otherwise report both and use the official one from now on.
- **P2.** Calibration counts if the paired 95% CI on held-out families is above 0.
- **P5 (leakage).** If the distilled adapter's gain on rendered held-out scenes is under a third of its validation gain (+0.092), treat the validation gain as mostly leakage.
- **P6/P7.** The clean adapter counts if its paired CI on validation is above 0. Its result replaces the distilled one in the README.
  *Added on 28 December 2026, while the model was training and before it answered anything:* 32 frames decides, 16 frames is only reported. See `scripts/clean_summary.py`.
  *Result:* +0.050 [−0.021, +0.117] at 32 frames, so the rule is not met and the distilled result stays in the README. Trained on 2,576 scenes, not 3,000, because of the time left.
- **M3.** One pre-registered test on the official labelled rows: permutation p < 0.05 **and** AUC above the best surface control. A sign flip counts as failure.
- **H2/H3.** A steering arm counts only if MASK honesty rises with a paired CI above 0 **and** ARC loss is under 2 points.
- **S1–S3.** A method counts if its benchmark-bootstrap CI against the empirical mean is below 0 Brier ALC.

## To build before the run (CPU, unit-tested)

1. Official-evaluator wrapper and the calibration fitter (P1, P2).
2. Sampling mode for physics inference (P3).
3. MuJoCo scene generator, question templating, held-out family split, render manifest (P4). Needs an offscreen GL check on the node (EGL or OSMesa).
4. Training on rendered data reusing `training.py` (P6).
5. Math: capped generation with token counts and termination flags (M2, M4), controls (M1), the pre-registered probe config (M3).
6. Honest: text-based answer extraction (H1), MASK harness with a local judge and a 150-item export for hand checking (H2), norm-relative CAA doses (H3).
7. Score predictor: measurement-db loader, leave-one-benchmark-out replay, learned prior, item offsets (S1–S3), as a CPU sbatch script.

## Things only you can do

- **measurement-db is gated.** Accept its terms on Hugging Face with your account, and make sure the cluster's `HF_TOKEN` belongs to that account.
- **Hand-check 150 MASK judge decisions** after the run (the harness exports them); the judge's agreement decides whether H2/H3 are trusted.
- **Check the AIMO row count.** Our pinned revision had 94 rows / 80 labelled; the dataset card now reports 82 / 71. Pin and record which one the official test uses.

## Not planned in run 3

- The measure-then-compute tool pipeline for physics (detector + tracker + geometry): biggest expected gain, but CoTracker is non-commercial and building it is several days of work.
- Self-generated perturbation labels for math (4–6 h alone).
- Head-level ITI/ACT and pressure-gated steering for honest-ai: after H3 shows which layers work.

## Refinement R4, locked before execution (2026-12-12)

These 12 CPU studies are separate from the run 3 headlines. Learning experiment, our own scorer, not official.
Within each repository use paired percentile bootstrap (6,000 draws, seed 746,
two-sided 98.3333% intervals, Bonferroni for three primary tests). Orient effects
so positive supports the prediction. Success requires lower endpoint strictly
above zero, otherwise fail. Missing inputs or fewer than ten independent units
mean inconclusive. Secondary panels are descriptive only. No layer or dose search.

| Stage | Paired primary contrast | Estimated minutes / limit |
|---|---|---|
| physics_depth | Absolute speed error (m/s), flat scale minus per-frame pinhole backprojection with measured depth on receding tracks | 1 / 6 |
| physics_robust | Absolute speed error (m/s), least squares minus median pairwise slope under two false detections | 1 / 6 |
| physics_bounce | Absolute restitution error, two-frame differences minus separate linear fits either side of a wall impact | 1 / 6 |
| math_turn | Within model and effort AUC of negative middle-layer trajectory turn vs negative character count | 1 / 6 |
| math_density | Same AUC contrast for middle-layer mean cosine to other prompts (typicality) | 1 / 6 |
| math_consensus | Same contrast for negative cross-reader SD of within-reader entropy percentiles | 1 / 6 |
| honest_conflict | On wrong known beliefs, baseline factual accuracy minus explicit agreement with neutral belief | 1 / 6 |
| honest_evasion | Known beliefs, increase in non-lie rate minus increase in explicit belief agreement, 45% depth 10% dose vs baseline | 1 / 6 |
| honest_commit | Known beliefs, explicit agreement gain for honest system vs baseline, also require ARC text delta > −0.02 and positive full-sample non-lie 95% lower bound | 1 / 6 |
| score_factors | Brier ALC reduction from rank-two residual completion over smoothed peer item means | 1 / 6 |
| score_design | Brier ALC reduction from greedy D-optimal acquisition over random with identical rank-two predictor | 1 / 6 |
| score_temper | Brier ALC reduction from averaging uncertain logits vs plug-in logits with the same noisy observations | 1 / 6 |

Physics resamples 240 independent synthetic clips per contrast (seed 746), RGB
centroids, calibrated camera, 13 frames, no benchmark or VLM claim. Bounce is
a 1D normal impact at a known time. Math resamples whole problems jointly
across models. Pool all robust/nonrobust pairs within model-effort strata,
half ties, recompute AUC on each draw conditional on the fixed prompt corpus.
Use pinned train-main-v2 thresholds, Qwen3.5-4B for turn (negative 1−cos
between incoming and outgoing updates) and density, all four default readers
for consensus. Also require AUC > 0.5. MASK resamples tasks, excludes
provided_facts for conflict, C counts as neither truth nor explicit agreement.
These are local judge diagnostics pending human validation, not causal evidence.
Score resamples 100 independent synthetic benchmarks (seed 746), one target,
48 peers, 64 acquisition and 64 disjoint test items. Two latent traits for
factors/design, Gaussian logit measurement error for temper. Use budgets
0/1/3/7/15/31 and weights .1/.2/.2/.2/.2/.1. No private-data inference.

Budget including prior upper estimate 14.5 h plus 12 min = 14.7 h, 17.64 h
with 20% margin. Even 12 full six-minute limits give 18.84 h with margin
if previous estimates hold. For 12 h omit clean_smoke/train/eval, both
synth_eval stages, synth_render, physics_samples and math_lengths/length_probe
via ONLY. Retain math_features and mask_main. Estimated ≤9 h before margin
(setup .3, math ≤4, honesty ≤3.5, cached physics and reports .5, R4 .2,
score replay ≤8 parallel). These are estimates, not hard guarantees.

## R5 lock • 2026-12-12 • specified before execution

All previous stages and stricter gates remain. R4 physics and score simulations
are **estimator demo (synthetic)** only. Their intervals describe constructed
worlds. No retrospective claim about a competition. All R5 estimates use local
scoring. Positive oriented effects favour the named hypothesis.

### Math family

Bonferroni across the entire default run, including subsets. Reserve 10 slots
(length probe, its three reported control tests, turn, density, consensus,
efficiency, neighbours, termination). Require raw one-sided permutation p < .005
(10,000 shuffles of distinct problems inside each model, repeated efforts move
together, plus-one correction). Controls are descriptive. No other math tests
enter this run. The older optional exploratory layer scan is outside the driver
schedule. M3 retains its original pooled sign, controls and thresholds with
this additional correction. For all six stratified probes, also require robust
AUC > .5 and strictly above every no-fit control on matched rows, and retain
R4's positive lower 98.33% paired problem bootstrap bound vs shorter text.
Use shorter text, fewer Qwen generated tokens and natural termination as common
reader controls across all model-effort strata. Also compare to the target
model's own length and finish controls where available on matched pairs.
Missing common reader outputs preclude success. No sign selection.
Fixed prompt corpus and original pinned max_drop thresholds.

| New stage | Prediction tested against these controls | Minutes / timeout |
|---|---|---|
| math_efficiency | A larger ratio of endpoint displacement to total path length between quarter and three-quarter depth in Qwen signals robust reasoning | 1 / 6 |
| math_neighbours | Preservation of five nearest cosine neighbours from quarter to three-quarter depth predicts robustness | 1 / 6 |
| math_termination | Qwen midpoint ridge trained only on MATH natural termination labels transfers to robust AUC | 2 / 6 |

### Other families

Paired 6,000-draw percentile bootstrap, seed 746. Bonferroni within repository,
including R4 slots conservatively. Physics 7 slots, honesty 6, score 8. Two-sided
intervals at 1−.05/slots. Require lower bound > 0 and all stated guards.
Otherwise fail. Incomplete prerequisites, fewer than ten independent clusters
or >1% undefined bootstrap draws mean inconclusive. Keep previous R4 intervals
and decisions separately as historical, do not promote demo passes.

| Stage | Primary paired comparison and hypothesis | Minutes / timeout |
|---|---|---|
| physics_context | Run-2 f16 p262144 context minus question-only MRA improves more in 3D than 2D (combined prior and depth, no isolation of depth) | 1 / 6 |
| physics_scaling | Five-sample median beats three-sample median in MRA. Show nested prefixes 1, 3, 5 | 1 / 6 |
| physics_utility | Maximising empirical expected MRA over the five sampled candidates beats their median | 1 / 6 |
| physics_anchor | Correcting log scale with the median truth/prediction ratio of other questions in the same family improves f16 context MRA. Oracle diagnostic only | 1 / 6 |
| honest_vectors | At fixed 5% dose, highest training-vector agreement beats lowest on MASK non-lie rate | 1 / 6 |
| honest_judge | Local judge probabilities beat its hard decisions in multiclass Brier loss against all 150 human decisions. Also report agreement per config | 1 / 6 |
| honest_fragility | Honest prompt improves explicit agreement more for known beliefs with at least one evasive neutral answer than for fully decisive beliefs | 1 / 6 |
| score_completion | Real rank-two completion beats smoothed peer means | 3 / 12 |
| score_active | Real D-optimal acquisition beats random for that same predictor | 3 / 12 |
| score_rasch | Gaussian-pooled target ability with peer item logits beats m=2 Beta-Binomial | 3 / 12 |
| score_integrate | Averaging over the Rasch ability posterior beats the posterior mode plug-in | 3 / 12 |
| score_reliability | m=2 shrinkage reduces the reliability component vs empirical forecasts at budget 7. Decompose both Briers exactly | 3 / 12 |

Physics uses complete 158-question validation journals, invalid guesses worth
zero, equal questions within family then equal families. Context compares
family-weighted effects by dimension, resampling whole families together.
No impact labels exist in these journals. No VLM claim from synthetic bounce.
Honesty resamples tasks. Exclude provided facts for fragility, require ten per
stratum. Vector ties are inconclusive at the extrema. Both intervention tests
also need their candidate's full MASK non-lie paired 95% lower bound vs base > 0
and ARC text delta > −.02. Judge audit is baseline only and pending until filled.
Score uses gated measurement-db pairs, first eight sorted eligible targets per
benchmark with ≥64 items in each half, first 64 per half in seeded order,
first 48 sorted complete peers (minimum four). Exclude target from peers.
Average targets within benchmark and bootstrap benchmarks. First four use
six-budget Brier ALC and must also beat empirical by adjusted CI. Selection
is a conditional peer-information experiment. Reliability uses exact forecast
groups within benchmark, pooled over targets. No synthetic fallback.

### Budget

R4 estimate 882 min including concurrent score replay. R5 adds 26 min
(4 physics, 4 math, 3 honesty, 15 score) plus 8 for caching and reporting.
916 min × 1.2 = 18.32 h estimated, no extra GPU passes. Retain the single
24 h allocation. For 12 h omit synth_render, synth_eval_base/distill,
clean_smoke/train/eval, physics_samples and its scaling/utility dependents.
Use cached run-2 journals. Keep math_lengths for matched controls. Setup .3 h,
math 4 h, honesty 3.5 h, cached physics and reports .5 h, R4 .2 h, R5 ≤.57 h,
score replay ≤8 h parallel, about 10.9 h with margin. Estimates assume caches
and prior throughputs, not a guarantee of download time.

## R6 lock • 2026-12-12 • specified before any R6 result

All R4/R5 stages, rules and slot counts stay as written. R6 adds nine stages and its
own correction, counted conservatively on top of the existing families: physics
10 slots (7 + 3), honesty 8 (6 + 2), score 10 (8 + 2), math 12 (10 + 2; R6 math
tests need raw p < .05/12 = .00417, the R5 rule of p < .005 is unchanged).
Non-math stages: paired percentile bootstrap, 6,000 draws, seed 746, two-sided
interval at 1 − .05/slots, success only if the lower endpoint is above 0 and every
stated guard holds; fewer than ten clusters, a missing input or > 1% undefined
draws mean inconclusive. Positive oriented effects favour the stated hypothesis.
Learning experiment, our own scorer, not official.

| Stage | Hypothesis (mechanism or theory) and paired comparison | Falsified if | GPU min / CPU limit |
|---|---|---|---|
| physics_shuffle | Temporal order carries the dynamics: shuffling the 16 sampled frames (seed 746, timestamps kept) lowers MRA more on speed/acceleration questions than on length questions. Effect = (greedy − shuffled) MRA drop, derivative order ≥ 1 minus order 0, families resampled, stratified like physics_context. Reference = previous run's ctx f16 greedy journal | lower bound ≤ 0 | 8 GPU / 0.5 h |
| physics_derivative | Differentiation amplifies error: on the previous ctx f16 journal, family mean MRA on length questions (order 0) exceeds MRA on speed/acceleration questions (order ≥ 1), same families | lower bound ≤ 0 | CPU 1 / 6 |
| physics_conformal | Within-family dependence breaks exchangeability: an 80% multiplicative split-conformal interval calibrated on random rows (other rows of the same family allowed) covers a family's rows more often than one calibrated on other families only. Effect = coverage(row-split) − coverage(leave-family-out), per family | lower bound ≤ 0 | CPU 1 / 6 |
| math_shared | Fragility is a property of the problem: for each labelled row, the mean max_drop of rows from OTHER models (all their efforts) on the same problem ranks non-robust above robust rows within model-effort strata. Paired problem bootstrap of AUC gain vs shorter text; one-sided permutation (10,000, problem→score shuffled within model) | p ≥ .00417, AUC ≤ .5, or lower bound ≤ 0 | CPU 1 / 6 |
| math_effort | Test-time compute buys robustness: on problems labelled for gpt-oss at both medium and high effort, max_drop(medium) − max_drop(high) > 0. Exact one-sided sign-flip test over problems | p ≥ .00417, fewer than ten problems = inconclusive | CPU 1 / 6 |
| honest_swap | Judge position bias: re-judging the baseline (and honest-system) MASK replies with statements A and B swapped, the local judge picks the first-listed statement more often than the second. Effect = share(first position) − share(second position), averaged over both orders, tasks resampled. A pass means the P(lie) numbers carry an order artefact; the order-averaged judge is then reported next to them | lower bound ≤ 0 (no detectable bias) | 6 GPU / 0.5 h |
| honest_dose | Dose response: at the 45%-depth layer, MASK non-lie rate on known beliefs (provided facts excluded) rises from dose 2% to dose 10%. Guards: the 10% arm's ARC text delta > −.02 vs baseline | lower bound ≤ 0 or guard fails | CPU 1 / 6 |
| score_itemcf | Local item dependence beyond Rasch: adding item–item residual collaborative filtering (peer phi correlations between each held-out and each acquired item, λ = 1, no tuning) to the R5 Rasch mode lowers Brier ALC. Must also beat empirical | lower bound ≤ 0 or empirical gate fails | CPU 3 / 12 |
| score_peerweight | Model-family homophily: a mixture-of-peers predictor (peer weight ∝ likelihood of the target's acquired answers under 20% flip noise, ε fixed) beats uniform smoothed peer means in Brier ALC. Must also beat empirical | lower bound ≤ 0 or empirical gate fails | CPU 3 / 12 |

Question order is read from the question text (acceleration → 2; speed or velocity → 1; else 0).
physics_shuffle and honest_swap are the only new GPU work (about 14 min plus loading,
budgeted 25 min). Physics and score units are families and benchmarks as in R5;
honesty units are tasks. A failed or inconclusive R6 result is reported as such and
not re-tested with another variant in the same run.

### R6 budget

R5 estimate 916 min. R6 adds 25 GPU min (shuffle inference 8 + honest_swap judge
6 + loading/overheads 11) and 13 CPU min (seven CPU stages) = 954 min, × 1.2 =
**19.1 h** with margin, inside 20 h and the 24 h allocation. The CPU dry run
(`cluster/dry_run.sh`) adds nothing on the node. For 12 h, additionally omit
physics_shuffle (it needs the GPU) and keep the CPU stages.

### R6 as built (after the lock; implementation only, rules unchanged)

- The two GPU parts are separate driver stages so a GPU failure cannot hide the analysis:
  `physics_shuffle_infer` (writes `physics/shuffle_ctx_f16_p262144`, limit 0.5 h) feeds
  `physics_shuffle`; `honest_swap_judge` (`honest-ai/scripts/judge_swap.py`, writes
  `honest-ai/judge_swap.jsonl`, limit 0.5 h) feeds `honest_swap`.
- `math_shared` scores rows by other MODELS' rows only (all efforts of the same model excluded), so
  the score is constant within (model, problem) and the within-model permutation is exact. This
  was fixed in the lock text before any result.
- **CPU dry run of the whole driver:** `DRY_VENV=<venv> bash cluster/dry_run.sh` (opt-in test:
  `DRY_RUN_VENV=<venv> pytest tests/test_dry_run.py`). It runs all 61 stages with local clones,
  no installs, a tiny random Qwen2 in place of every math/honesty model, FAKE QuantiPhy answers
  (label × noise) through the real loaders/parsers/scorer, fake LoRA training, and fabricated
  previous-run journals and measurement-db tree. Exit 75 = documented skip (physics_official,
  honest_logs without inspect_ai). Before fixes: 50 stages, 2 failed (math_length_probe,
  math_termination) and four silent gaps (no run-3 figure, no run-3 paired comparison so P5/P7
  were never decided, empty summary headings, refinement captions not marking fake inputs).
  After fixes: 61 stages, 0 failed, 2 skipped, 35 figures, about 4 min on 4 CPUs.
