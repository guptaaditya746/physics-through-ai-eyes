<h1 align="center">Physics Through AI's Eyes</h1>

<p align="center"><i>Can a 4B vision-language model measure size, speed and acceleration from video?</i></p>

<p align="center"><img alt="NeurIPS 2026: QuantiPhy" src="https://img.shields.io/badge/NeurIPS%202026-QuantiPhy-4c6ef5"> <img alt="status: concluded" src="https://img.shields.io/badge/status-concluded-lightgrey"> <img alt="tests: 319 passed" src="https://img.shields.io/badge/tests-319%20passed-2ea44f"> <img alt="python: 3.10+" src="https://img.shields.io/badge/python-3.10+-3776ab"></p>

<p align="center"><img src="docs/figures/physics_effects.png" alt="Forest plot of paired MRA effects and heatmap of MRA by setting and category" width="100%"></p>

<p align="center"><b>Four-repo study:</b> <a href="https://github.com/guptaaditya746/physics-through-ai-eyes">Physics</a> · <a href="https://github.com/guptaaditya746/math-reasoning-detective">Math</a> · <a href="https://github.com/guptaaditya746/honest-ai">Honesty</a> · <a href="https://github.com/guptaaditya746/ai-score-predictor">Score prediction</a> · <a href="https://github.com/guptaaditya746/physics-through-ai-eyes/blob/main/STUDY_CONCLUSION.md">Conclusion</a></p>


**TL;DR.** On 158 validation questions, more frames, more pixels and extra context barely move the score
(base model ≈ 0.44 MRA). The model under-estimates by 15–45%. The one significant gain, distillation
(+0.092), comes from a teacher that saw every validation video, so it is an upper bound.

## Results

Run `20261211-201417`, 1× H100 NVL, Code-as-World-VL-4B, greedy decoding, equal-weight MRA.

| Comparison (paired, same 158 rows) | Δ MRA | 95% CI | p |
| :-- | --: | :-: | --: |
| Distilled LoRA vs base | **+0.092** | [+0.041, +0.142] | 0.001 |
| Prior + depth context vs none (6 settings) | +0.009 to +0.036 | all span 0 | 0.16–0.73 |
| 48 vs 16 frames | +0.001 | [−0.030, +0.030] | 0.92 |
| 524k vs 262k pixels | +0.004 | [−0.015, +0.025] | 0.68 |

<p align="center"><img src="docs/figures/quantiphy_sweep.png" alt="MRA against frames per category with bootstrap bands" width="100%"></p>

<sub>MRA against frames, one panel per category, 95% bootstrap bands. The curves are flat.</sub>

<p align="center"><img src="docs/figures/distill_training.png" alt="Distillation loss and learning-rate schedule" width="62%"></p>

<sub>Distillation training: 2,991 pseudo-labelled questions, 374 steps, 2.5 h.</sub>

## Approach

- **Inference:** video sampled at 16–48 frames; strict answer parsing, with an opt-in mode that accepts a bare number.
- **Scoring:** our own re-implementation of the benchmark's MRA metric, with paired bootstrap comparisons.
- **Distillation:** LoRA on pseudo-labels from [ComTrackB](https://github.com/SuperCuteCC/ComTrackB),
  validation video families removed. The [overlap audit](docs/overlap-audit.md) explains why this is still contaminated.
- **Run 3 (built, not executed):** MuJoCo-rendered scenes with exact answers, scale calibration, 5-sample medians
  and a clean adapter. See [`cluster/NEXT_RUN_PLAN.md`](cluster/NEXT_RUN_PLAN.md).

## Quick start

```bash
pip install -e .
PYTHONPATH=src python -m pytest -q tests      # 319 tests, CPU only
bash cluster/dry_run.sh                       # whole pipeline on CPU with tiny stand-ins
bash cluster/run_all.sh                       # the real run: one GPU with at least 80 GB
```

## Layout

```
src/physics_through_ai_eyes/   inference, MRA scoring, training, scene renderers (NumPy, MuJoCo)
cluster/                       run driver, paired comparisons, figure scripts
runs/20261211-201417/          scores, logs and figure data of the executed run
docs/                          figures, ideas log, research notes, overlap audit
```

## Status

The study is closed. Read [STUDY_CONCLUSION.md](STUDY_CONCLUSION.md) for all four repos in one figure,
and [docs/ideas-log.md](docs/ideas-log.md) for what worked, what did not, and why.

> Learning experiments on our own scorers and public data. Not official competition scores; not comparable to leaderboard numbers.

**Sources.** [QuantiPhy competition](https://quantiphy.stanford.edu/competition/) ·
[benchmark and evaluator](https://github.com/PaulineLi/QuantiPhy) ·
[ComTrackB](https://github.com/SuperCuteCC/ComTrackB). No third-party code, weights or data are committed;
attribution is in [NOTICE.md](NOTICE.md).
