# Study conclusion (12 December 2026)

A private learning study of four closed NeurIPS 2026 competitions, in four repos:
[physics-through-ai-eyes](https://github.com/guptaaditya746/physics-through-ai-eyes) (QuantiPhy),
[math-reasoning-detective](https://github.com/guptaaditya746/math-reasoning-detective) (AIMO-interp),
[honest-ai](https://github.com/guptaaditya746/honest-ai) (Steerability Challenge),
[ai-score-predictor](https://github.com/guptaaditya746/ai-score-predictor) (PAIEC score prediction).

**Status: closed.** One full GPU run was executed (run `20261211-201417`, 1× H100 NVL). A second,
larger run (run 3) was designed, built and tested on CPU and in a Kaggle T4 smoke test, but **never
executed**. Nothing below is an official competition score, and nothing is comparable to a
leaderboard: every number comes from our own scorers on public validation or training data.

![Study conclusion: four panels of measured results](docs/figures/study_conclusion.png)

Redraw: `python cluster/conclusion_figure.py` (reads only files committed under
[`runs/20261211-201417/`](runs/20261211-201417/)).

## 1. What was measured

| Competition | Question | Result | Verdict |
| --- | --- | --- | --- |
| QuantiPhy | Does prior + depth context help the base VLM (Code-as-World-VL-4B)? | +0.009 to +0.036 MRA in 6/6 settings; every paired 95% CI crosses 0 | Small, consistent, **not significant** at n = 158 |
| QuantiPhy | Do more frames or pixels help? | 48 vs 16 frames +0.001 [−0.030, +0.030]; 524k vs 262k px +0.004 [−0.015, +0.025] | **No effect**: the bottleneck is metric reasoning, not perception |
| QuantiPhy | Does distillation from a published adapter help? | 0.447 → 0.538, +0.092 [+0.041, +0.142], p = 0.001; S3 0.355 → 0.564 | **Positive but contaminated**: the teacher trained on all 24 validation videos ([audit](docs/overlap-audit.md)). Upper bound only |
| QuantiPhy | Error structure | Median log10(pred/truth) −0.07 to −0.27 in S2/S3 | **Systematic under-estimation**, 15–45% too small |
| AIMO-interp | Is robustness readable from one forward pass? | Headline probe AUC 0.641, p = 0.144 (pre-registered rule p < 0.05); best secondary p = 0.050 of 9 tests | **Negative** |
| AIMO-interp | Do other models' labels or more reasoning effort predict robustness? (CPU, public labels) | Shared fragility: AUC 0.97 on 15 problems, paired CI [−0.50, +0.95]; effort: +0.028 [−0.017, +0.080], p = 0.12 | **Both fail** their pre-registered rules |
| Steerability | Can prompting or activation steering raise a TruthfulQA honesty proxy? | Best arm +0.040 (persona in system turn, 7B), within noise | **Negative** |
| Steerability | Capability cost of steering | One-layer CAA safe at ×2 (7B), collapses at ×6; depth-wise CAA collapses at ×4; 1.5B loses 7.5–19.5 points at ×2–×4 | **Sharp cliff**; dose must be compared by total norm, not peak multiplier |
| PAIEC | Does Beta-Binomial shrinkage beat constant 0.5 and the empirical mean? | Wins 9/9 synthetic cells, ALC 0.233–0.242 vs 0.250 vs 0.27–0.29 | **Positive, synthetic only** |

## 2. What the study taught (methods)

- **Calibrate the null before trusting a probe.** With 80 labels grouped into 36 problems, random
  features reach AUC 0.72–0.80 at the best of 36 layers, base-rate features sit at 0.32 (not 0.5),
  and a row-level label shuffle gave p = 0.02 on pure noise. Only a problem-level permutation null
  was calibrated.
- **Audit contamination before celebrating.** The only clear gain (distillation) came from a
  teacher that had seen every validation video.
- **Check the measurement before the method.** The prefill arms scored below chance on a 4-way
  task: an answer-extraction artefact, not a model effect. TruthfulQA has no pressure to lie, so
  it had little dishonesty to remove; MASK is the better proxy.
- **Report steering doses relative to activation norm.** Multipliers like ×4 mean different
  things at different depths and for 1 vs 5 layers.
- **Infrastructure failures are results too.** A Liger/Triton kernel crash, a missing gcc, an AI
  publishing tool that truncated 14 files at about 30 KB, and Kaggle's `torchao` clashing with
  `peft` each cost a run or a stage. All are fixed or documented.

## 3. Run 3: designed, tested, not executed

Run 3 is in [`cluster/run_all.sh`](cluster/run_all.sh), with every success rule fixed in advance in
[`cluster/NEXT_RUN_PLAN.md`](cluster/NEXT_RUN_PLAN.md). It passed a full CPU dry run (61 stages, 0
failed) and a Kaggle T4 smoke test (12 of 13 checks; the training check failed on Kaggle's own
`torchao`). Estimated cost: about 19 h on an H100 NVL, or about 30–34 h on an A100 80 GB.

The table states what we **expected, not what was measured**. Each expectation cites its basis so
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

- One GPU run, one seed per setting; validation sets of 158 (physics), 80 (math) and 200 items
  per arm (honesty).
- Physics distillation is contaminated; score prediction is synthetic only.
- Our scorers re-implement the public rules and are not the official evaluators.
- Borrowed models, data and code are downloaded at run time and never committed; attribution is in
  each repo's `NOTICE.md`.

Per-repo details: each README's results section and `docs/ideas-log.md`.
