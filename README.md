# Physics Through AI’s Eyes

## The problem

Can an AI watch a video and measure what is happening? For example, given the size of a boat as a reference, can it estimate how fast the boat is moving? The challenge is to calculate real numbers from visual evidence, not just make a plausible guess.

The QuantiPhy Challenge asks systems to estimate physical quantities such as size, speed, and acceleration from videos. Answers are measured by numerical accuracy.

## Example

A video shows a ball moving across a table. If the table’s length is known, estimate how far the ball travels and how fast it moves.

## Model workflow

This repository contains an independently written video inference and answer-only LoRA fine-tuning path based on the method described by [JX intelligence's ComTrackB solution](https://github.com/SuperCuteCC/ComTrackB). It also includes motion-from-tracks calculations, strict answer parsing, and an implementation of the benchmark's MRA metric.

The base model is the public Code-as-World-VL-4B checkpoint that team reports using. The original team reports first place in the Open-Weight Track. Their code, model adapter, training data, and scores are not copied or bundled here. This repository does not claim their result.

## Sources

- [Official QuantiPhy competition](https://quantiphy.stanford.edu/competition/)
- [QuantiPhy benchmark and official evaluator](https://github.com/PaulineLi/QuantiPhy)
- [Published participant solution](https://github.com/SuperCuteCC/ComTrackB)

## Study conclusion

**Closed (12 Dec 2026).** One H100 run measured: no significant gain from context, frames or pixels, systematic under-estimation, and a +0.092 MRA gain from distillation that is contaminated (upper bound only). Run 3 (calibration, sampling, MuJoCo scenes, clean adapter) is built and tested but was never executed.

![Study conclusion: four panels of measured results](docs/figures/study_conclusion.png)

Full write-up, including what run 3 was expected to show (expectations, not measurements): [STUDY_CONCLUSION.md](STUDY_CONCLUSION.md).

## Results (run 20261211-201417, 1× H100 NVL)

**Setup.** Base model Code-as-World-VL-4B, greedy decoding, bare numbers accepted. Eval: public validation split, 158 rows, 4 categories (S2/D2/S3/D3), equal-weight MRA, own scorer (not the official evaluator). 12-cell sweep: {question-only, +prior+depth context} × {16, 32, 48} frames × {262k, 524k} px/frame. Inference: about 7 min per cell.

| Finding | Δ avg MRA | paired 95% CI | p |
| --- | --- | --- | --- |
| Distilled LoRA vs base (ctx, 32 f, 262k) | **+0.092** | [+0.041, +0.142] | 0.001 |
| +prior/depth context (mean of 6 matched cells) | +0.024 | each CI spans 0 | 0.16–0.73 |
| 48 vs 16 frames | +0.001 | [−0.030, +0.030] | 0.92 |
| 524k vs 262k px/frame | +0.004 | [−0.015, +0.025] | 0.68 |

![Left: forest plot of paired effects on average MRA. Right: heatmap of MRA by setting and category](docs/figures/physics_effects.png)

- **Visual budget is saturated.** Frames and resolution have no measurable effect: the bottleneck is metric reasoning, not perception bandwidth.
- **Context gives a small, consistent gain.** Positive in 6/6 cells, mainly D2 (+0.03 to +0.08) and S3; not significant at n = 158. Invalid (zero) answers drop from 5–7 to 3–5.
- **Systematic under-estimation.** Median log10(pred/truth) is −0.07 to −0.27 in S2/S3 across all cells (answers about 15–45% too small).
- **Distillation is the only lever that clears noise.** +0.092 overall; S3 0.355 → 0.564, D3 0.577 → 0.655; 0 invalid rows.

![MRA against frames per video, per category, with 95% bootstrap bands](docs/figures/quantiphy_sweep.png)

### Distillation (learning experiment)

LoRA, 1 epoch, 374 steps × 8 rows, peak LR 2e-5, answer-token loss, 2.5 h. Data: 2,991 official test questions with **ComTrackB model outputs as pseudo-labels** (not ground truth). Every validation video *family* was removed (−298 rows, −48 videos; plain video-ID filtering would leak 15 families). Loss 2.19 → 1.01, plateau after about 150 steps.

![Training loss with moving average and learning-rate schedule](docs/figures/distill_training.png)

**Caveat.** The teacher was trained on a pool containing all 24 validation videos ([overlap audit](docs/overlap-audit.md)). Scene-specific knowledge can transfer through the labels, so +0.092 is an upper bound, not a clean generalisation estimate.

### Prior runs (question-only prompt)

| Hardware | Precision | Avg | S2 | D2 | S3 | D3 |
| --- | --- | --- | --- | --- | --- | --- |
| Kaggle T4 | fp16 | 0.424 | 0.397 | 0.370 | 0.360 | 0.570 |
| A100 20 GB slice | bf16 | 0.422 | 0.394 | 0.373 | 0.336 | 0.587 |

Strict unit checking: 0.265 (the model omits units in 41.8% of answers).

**Reproduce.** [`cluster/run_all.sh`](cluster/run_all.sh) (full pipeline, 8–14 h), [`cluster/paired_compare.py`](cluster/paired_compare.py), [`cluster/plot_results.py`](cluster/plot_results.py), [`cluster/extra_figures.py`](cluster/extra_figures.py). Raw scores and logs: [`runs/20261211-201417/`](runs/20261211-201417/).

Attribution and licenses are in [NOTICE.md](NOTICE.md). See [implementation details](docs/implementation.md) for setup and limits.

> **Caveat on adapters:** all 24 validation videos also occur in ComTrackB's training pool, so any score measured with their adapter on this validation set is not a clean generalisation estimate. See [docs/overlap-audit.md](docs/overlap-audit.md).
