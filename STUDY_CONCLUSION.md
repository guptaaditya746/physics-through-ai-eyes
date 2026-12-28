# Study conclusion (12 December 2026)

A private learning study of four closed NeurIPS 2026 competitions, in four repos:
[physics-through-ai-eyes](https://github.com/guptaaditya746/physics-through-ai-eyes) (QuantiPhy),
[math-reasoning-detective](https://github.com/guptaaditya746/math-reasoning-detective) (AIMO-interp),
[honest-ai](https://github.com/guptaaditya746/honest-ai) (Steerability Challenge),
[ai-score-predictor](https://github.com/guptaaditya746/ai-score-predictor) (PAIEC score prediction).

**Status: closed on 12 December, reopened on 28 December 2026.** One full GPU run was executed (run `20261211-201417`, 1× H100 NVL). Of the
larger run 3, **the first tests were run on 28 December**; section 3 lists what is measured and what is still only expected. Nothing below is an official competition score, and nothing is comparable to a
leaderboard: every number comes from our own scorers on public validation or training data.

![Study conclusion: four panels of measured results](docs/figures/study_conclusion.png)

Redraw: `python cluster/conclusion_figure.py` (reads only committed files: [`results/`](results/README.md) and
[`runs/20261211-201417/`](runs/20261211-201417/)).

*Corrected on 28 December 2026: physics intervals now draw whole videos, and some statements about the math and
score-prediction studies were wrong. The old text is in the git history.*

## 1. What was measured

| Competition | Question | Result | Verdict |
| --- | --- | --- | --- |
| QuantiPhy | Does prior + depth context help the base VLM (Code-as-World-VL-4B)? | +0.009 to +0.036 MRA in 6 settings; every paired 95% CI crosses 0; average +0.024 [−0.031, +0.077] | **Not significant.** The 6 settings reuse the same 158 questions, so they are not 6 separate confirmations |
| QuantiPhy | Do more frames or pixels help? | 48 vs 16 frames +0.001 [−0.023, +0.035]; 524k vs 262k px +0.004 [−0.009, +0.015] | **No clear effect**, and a gain above about 0.035 is unlikely. Why the model fails was not tested |
| QuantiPhy | Does distillation from a published adapter help? | 0.447 → 0.538, +0.092 [+0.040, +0.148], p < 0.001; S3 0.355 → 0.564 | **Positive but contaminated**: the teacher trained on all 24 validation videos ([audit](docs/overlap-audit.md)) |
| QuantiPhy | Is that gain only leakage? 600 new simulated scenes | 0.402 → 0.467, +0.065 [+0.041, +0.090]; limit fixed before: +0.031 | **Not mostly leakage** |
| QuantiPhy | Does the order of the frames matter? | Shuffled minus ordered +0.006 [−0.027, +0.047] | **No sign of it**; 24 videos cannot rule out a small effect |
| Steerability | Does an honest prompt reduce lies under pressure (MASK, 1.5B, 300 questions)? | Lies 27% → 21%; avoided questions 22% → 32%; honest answers 32% → 29% | **Provisional**: fewer lies, not more truth ([details](https://github.com/guptaaditya746/honest-ai)) |
| QuantiPhy | Error structure | Median log10(pred/truth) −0.07 to −0.27 in S2/S3 (scale given as a size) | The typical answer is **14–46% too small** there; in D2/D3 there is no such clear pattern |
| AIMO-interp | Is robustness readable from one forward pass? | Headline probe AUC 0.641, p = 0.144 (pre-registered rule p < 0.05); smallest p = 0.050 among 11 tested feature sets | **Negative** |
| AIMO-interp | Do other models' labels or more reasoning effort predict robustness? (CPU, public labels) | Shared fragility: AUC 0.97 on 15 problems, paired CI [−0.50, +0.95]; effort: +0.028 [−0.017, +0.080], p = 0.12 | **Both fail** their pre-registered rules |
| Steerability | Can prompting or activation steering raise a TruthfulQA honesty proxy? | Best arm +0.040 (persona in system turn, 7B), within noise | **Negative** |
| Steerability | Capability cost of steering | One-layer CAA safe at ×2 (7B), collapses at ×6; depth-wise CAA collapses at ×4; 1.5B loses 7.5–19.5 points at ×2–×4 | **Sharp cliff**; peak multipliers of one-layer and depth-wise steering are not comparable; total dose is a likely explanation, but it was not measured |
| PAIEC | Does Beta-Binomial shrinkage beat constant 0.5 and the empirical mean? | Better on average in 9/9 synthetic cells, ALC 0.232–0.242 vs 0.250 vs 0.272–0.293; clear against the empirical mean in 9 of 9, against constant 0.5 in 8 of 9 | **Positive, synthetic only** |

## 2. What the study taught (methods)

- **Calibrate the null before trusting a probe.** In the real run the best single layer reached AUC 0.80,
  but it is the best of Olmo's 32 layers, and of 128 layers over four models. An early check with random
  features gave 0.72–0.80 for the best of 36 layers, so 0.80 is not evidence. Base-rate features sit at
  0.32 (not 0.5), and a row-level label shuffle gave p = 0.02 on pure noise. Only a problem-level
  permutation null was calibrated. (The two random-feature checks are quoted from the
  [math ideas log](https://github.com/guptaaditya746/math-reasoning-detective/blob/main/docs/ideas-log.md);
  their output was not saved.)
- **Resample the independent unit.** The 158 physics questions come from 24 videos. The first intervals
  drew single questions. Drawing whole videos widened the context intervals; no conclusion changed.
- **Audit contamination before celebrating.** The only clear gain (distillation) came from a
  teacher that had trained on every validation video.
- **Check the measurement before the method.** The prefill arms scored below chance on a 4-way
  task: probably an answer-extraction artefact, but this was not confirmed. TruthfulQA has no pressure to lie, so
  it had little dishonesty to remove; MASK is the better proxy.
- **Report steering doses relative to activation norm.** Multipliers like ×4 mean different
  things at different depths and for 1 vs 5 layers.
- **Infrastructure failures are results too.** A Liger/Triton kernel crash, a missing gcc, an AI
  publishing tool that truncated 14 files at about 30 KB, and Kaggle's `torchao` clashing with
  `peft` each cost a run or a stage. All are fixed or documented.

## 3. Run 3: what was expected, and what has been measured

Run 3 is in [`cluster/run_all.sh`](cluster/run_all.sh), with every success rule fixed in advance in
[`cluster/NEXT_RUN_PLAN.md`](cluster/NEXT_RUN_PLAN.md). It passed a full CPU dry run (61 stages, 0
failed) and a Kaggle T4 smoke test (12 of 13 checks; the training check failed on Kaggle's own
`torchao`). Estimated cost: about 19 h on an H100 NVL, or about 30–34 h on an A100 80 GB.

**Measured on 28 December 2026** ([numbers](results/run3_20261228.json), [chart](docs/figures/run3.png)):

| Experiment | Expected | Measured | Was the expectation right? |
| --- | --- | --- | --- |
| Scale calibration | +0.02 to +0.05 on S2/S3 | +0.002 [−0.003, +0.008] overall with one factor, −0.007 [−0.017, +0.001] with one per type | No |
| Median of 5 samples vs one normal answer | 0 to +0.02 | +0.035 [+0.009, +0.069] | Better than expected, but the strict interval only just clears zero |
| Distilled adapter on new scenes | Well below +0.092 | +0.065 [+0.041, +0.090] | Partly: smaller, but most of it stays |
| Clean adapter, trained on simulated scenes only | Gain on simulated scenes; 0 to +0.05 on the benchmark | +0.294 [+0.269, +0.320] on simulated scenes; +0.050 [−0.021, +0.117] on the benchmark | Yes, and its rule (interval above zero) was not met |
| Honest prompt on MASK (1.5B) | +9 to +12 points | 5.7 points fewer lies [1.3, 10.0] | Smaller, and mostly more avoiding |
| Steering on MASK (1.5B) | +5 to +13 points, under 2 capability points lost | At 10% strength fewer lies, but 3 to 3.5 capability points lost | No |

The next table states what we **expected before run 3, not what was measured**. Each expectation cites its basis so
a future run can be checked against it.

| Experiment | Expected (not measured) | Basis |
| --- | --- | --- |
| Physics: median of 5 samples vs greedy | 0 to +0.02 MRA | Errors are mostly a shared bias (under-estimation); a median removes variance, not bias |
| Physics: scale calibration, family-held-out | +0.02 to +0.05 on S2/S3 | Run-2 median log ratio −0.07 to −0.27 |
| Physics: distilled adapter on rendered scenes (leak check) | Gain well below +0.092 | Rendered scenes share no video with the teacher's training pool |
| Physics: clean adapter trained on MuJoCo scenes only | Gain on rendered test scenes; 0 to +0.05 on real QuantiPhy videos | Sim-to-real gap; physics research note |
| Math: reasoning-length probe, one official test | Likely inconclusive | Qwen3.5-4B hit a 512-token cap on trivial problems (Kaggle smoke), so length labels may be censored; one team's transfer to official labels failed |
| Steerability: local MASK baseline + honest system prompt | Real headroom; +9 to +12 points from the prompt | MASK paper reports +8.8 to +12.2 for system prompts |
| Steerability: norm-relative CAA on MASK | +5 to +13 points, under 2 ARC points lost at best dose | Research-note estimate, unverified |
| Steerability: prefill after the extraction fix | Collapse disappears | Below-chance capability points to parsing, not the model |
| PAIEC: Beta-Binomial on real measurement-db data | About 0.03 Brier ALC better than empirical mean | Participants report 0.206 vs 0.237 |
| PAIEC: learned prior, then pooled item difficulty | −0.002 to −0.010, then about −0.010 more with peers | Participant entries and arXiv 2612.00540 |

## 4. Limits

- One full GPU run plus the tests of 28 December, one seed per setting; validation sets of 158 questions on 24 videos (physics), 80 (math) and 200 items
  per arm (honesty).
- The +0.092 of the physics distillation is contaminated; the clean +0.065 comes from simulated scenes only; score prediction is synthetic only.
- Our scorers re-implement the public rules and are not the official evaluators.
- Borrowed models, data and code are downloaded at run time and never committed; attribution is in
  each repo's `NOTICE.md`.

Per-repo details: each README's results section and `docs/ideas-log.md`.
