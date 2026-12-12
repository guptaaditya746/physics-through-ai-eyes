# Refinement R4 | 12 December 2026

Learning experiment, our own scorer, not official. [Preregistration](../../cluster/NEXT_RUN_PLAN.md)
committed locally as e6165c0 before evaluation and published as [e8ffdbf](https://github.com/guptaaditya746/physics-through-ai-eyes/commit/e8ffdbfe83d052af2c4dae18f5932fc77a1fe90f). All ideas are recorded in the four logs.
No third-party data or model outputs are included here.

| Repo | New stages | New tests / total passed | Evidence |
|---|---|---|---|
| Physics | physics_depth, physics_robust, physics_bounce | 7 / 295 | Synthetic RGB tracks |
| Math | math_turn, math_density, math_consensus | 5 / 34 | Fixture checks only, needs math_features and pinned parquet |
| Honesty | honest_conflict, honest_evasion, honest_commit | 4 / 25 | Fixture checks only, needs mask_main and judge review |
| Score | score_factors, score_design, score_temper | 4 / 16 | Synthetic response matrices or Gaussian readings |

All 12 are CPU stages. Allow one minute each with a six-minute timeout.
Estimated full run 17.64 h including 20% margin. For 12 h omit rendering,
synthetic VLM evaluations, clean adapter stages, sampling and length generation/probe.
No new GPU code. No Slurm, full-size GPU, real AIMO/MASK or gated database run here.
Tiny random Qwen2 exercised the existing MASK harness on CPU.
The driver continued through an intentionally missing math input during a separate test.

Five synthetic predictions passed in constructed worlds only. The rank-two completion interval included zero.
D-optimal selection helped in the planted two-trait world. Marginalising ability
had a small benefit under correctly specified Gaussian noise. The physics gains
assume calibrated video, a simple marker and known impact time or depth.
None estimates competition performance. Positive effects favour the preregistered
direction. Intervals use 6,000 paired draws and account for three tests per repo.

Run selected stages with ONLY and reuse OUT for existing features or replies.
Redraw the six completed figures as vector PDF and 300 dpi PNG from this file alone
with the repository code and NumPy/Matplotlib.

```bash
python cluster/refinement.py redraw runs/refinement-r4/SUMMARY.md
```

[Depth](plots/physics_depth.png) · [Outliers](plots/physics_robust.png) · [Impact](plots/physics_bounce.png) · [Factors](plots/score_factors.png) · [Selection](plots/score_design.png) · [Uncertainty](plots/score_temper.png)
## physics_depth

**estimator demo (synthetic)**

Synthetic RGB • calibrated pinhole • 13 frames • exact depth for backprojection | 240 synthetic clips | supported

Absolute speed error (m/s) Flat scale 0.43476 vs Backproject 0.00434. Oriented effect +0.43043, paired 98.33% CI [+0.41415, +0.44643].

## physics_robust

**estimator demo (synthetic)**

Synthetic RGB • calibrated pinhole • 13 frames • two uniformly misplaced detections | 240 synthetic clips | supported

Absolute speed error (m/s) Least squares 0.49811 vs Median slope 0.00788. Oriented effect +0.49023, paired 98.33% CI [+0.43043, +0.55526].

## physics_bounce

**estimator demo (synthetic)**

Synthetic RGB • calibrated pinhole • 13 frames • known impact time, normal incidence | 240 synthetic clips | supported

Absolute restitution error Adjacent 0.03877 vs Segment fits 0.00530. Oriented effect +0.03346, paired 98.33% CI [+0.02909, +0.03813].

## score_factors

**estimator demo (synthetic)**

Synthetic • 48 peers • 2 latent traits • 64 held-out items | 100 synthetic benchmarks | failed

Brier ALC Peer mean 0.22760 vs Rank two 0.22391. Oriented effect +0.00369, paired 98.33% CI [-0.00506, +0.01272].

## score_design

**estimator demo (synthetic)**

Synthetic • 48 peers • 2 latent traits • 64 held-out items | 100 synthetic benchmarks | supported

Brier ALC Random 0.22391 vs D-optimal 0.20540. Oriented effect +0.01851, paired 98.33% CI [+0.01243, +0.02470].

## score_temper

**estimator demo (synthetic)**

Synthetic • Gaussian ability readings, known noise variance | 100 synthetic benchmarks | supported

Brier ALC Plug-in 0.20244 vs Integrated 0.20198. Oriented effect +0.00045, paired 98.33% CI [+0.00004, +0.00087].

## Refinement JSON

learning experiment, our own scorer, not official

```json
{"physics_depth": {"names": ["Flat scale", "Backproject"], "metric": "Absolute speed error (m/s)", "unit": "synthetic clips", "direction": -1, "context": "Synthetic RGB \u2022 calibrated pinhole \u2022 13 frames \u2022 exact depth for backprojection", "n": 240, "means": [0.4347625180142785, 0.004335144259317403], "ci": [0.41415116535888136, 0.4464339454525976], "delta": 0.43042737375496143, "draws": 6000, "status": "supported"}, "physics_robust": {"names": ["Least squares", "Median slope"], "metric": "Absolute speed error (m/s)", "unit": "synthetic clips", "direction": -1, "context": "Synthetic RGB \u2022 calibrated pinhole \u2022 13 frames \u2022 two uniformly misplaced detections", "n": 240, "means": [0.4981118493618182, 0.007879128850982926], "ci": [0.4304252921815533, 0.5552566664049566], "delta": 0.49023272051083533, "draws": 6000, "status": "supported"}, "physics_bounce": {"names": ["Adjacent", "Segment fits"], "metric": "Absolute restitution error", "unit": "synthetic clips", "direction": -1, "context": "Synthetic RGB \u2022 calibrated pinhole \u2022 13 frames \u2022 known impact time, normal incidence", "n": 240, "means": [0.038767166213698315, 0.005303870205813801], "ci": [0.029086936487758324, 0.038129276033710906], "delta": 0.033463296007884474, "draws": 6000, "status": "supported"}, "score_factors": {"names": ["Peer mean", "Rank two"], "metric": "Brier ALC", "unit": "synthetic benchmarks", "direction": -1, "budgets": [0, 1, 3, 7, 15, 31], "context": "Synthetic \u2022 48 peers \u2022 2 latent traits \u2022 64 held-out items", "bands": [[[0.22759925, 0.22759925], [0.22759925, 0.25292441501627816], [0.22759925, 0.24207908840762798], [0.22759925, 0.21745958836258864], [0.22759925, 0.19812655898606185], [0.22759925, 0.1902943282762334]], [[0.2230340640625, 0.2230340640625], [0.2230340640625, 0.2409258842440374], [0.2230340640625, 0.22996871485077527], [0.2230340640625, 0.20808470541932228], [0.2230340640625, 0.19102829306943336], [0.2230340640625, 0.18441197818507876]], [[0.23228804218750002, 0.23228804218750002], [0.23228804218750002, 0.26525075593503844], [0.23228804218750002, 0.25411025807287757], [0.23228804218750002, 0.22687794276065706], [0.23228804218750002, 0.20503096268524515], [0.23228804218750002, 0.19607308742968865]]], "n": 100, "means": [0.22759925000000003, 0.22390728798213477], "ci": [-0.005060809812599485, 0.012724546555767248], "delta": 0.0036919620178653156, "draws": 6000, "status": "failed"}, "score_design": {"names": ["Random", "D-optimal"], "metric": "Brier ALC", "unit": "synthetic benchmarks", "direction": -1, "budgets": [0, 1, 3, 7, 15, 31], "context": "Synthetic \u2022 48 peers \u2022 2 latent traits \u2022 64 held-out items", "bands": [[[0.22759925, 0.22759925], [0.25292441501627816, 0.2187090299676101], [0.24207908840762798, 0.21273833823890245], [0.21745958836258864, 0.19677736827659223], [0.19812655898606185, 0.1910464243768886], [0.1902943282762334, 0.1878188588392739]], [[0.2230340640625, 0.2230340640625], [0.2409258842440374, 0.2115772518604826], [0.22996871485077527, 0.20302657714033898], [0.20808470541932228, 0.1901691728070857], [0.19102829306943336, 0.18454662289438345], [0.18441197818507876, 0.18191018230220166]], [[0.23228804218750002, 0.23228804218750002], [0.26525075593503844, 0.22602158458362911], [0.25411025807287757, 0.22226807610257987], [0.22687794276065706, 0.20346165536409053], [0.20503096268524515, 0.19779410890918325], [0.19607308742968865, 0.1937523384583528]]], "n": 100, "means": [0.22390728798213477, 0.20539604305592626], "ci": [0.012433750629396506, 0.02470190240647548], "delta": 0.018511244926208602, "draws": 6000, "status": "supported"}, "score_temper": {"names": ["Plug-in", "Integrated"], "metric": "Brier ALC", "unit": "synthetic benchmarks", "direction": -1, "budgets": [0, 1, 3, 7, 15, 31], "context": "Synthetic \u2022 Gaussian ability readings, known noise variance", "bands": [[[0.21990477226199417, 0.21889670624892105], [0.2122308957233807, 0.21161540081232308], [0.2041901619666518, 0.2037208297132815], [0.19809645505283185, 0.19770693135664336], [0.19260008508405752, 0.19237072882742112], [0.19021659178946274, 0.19011439278279993]], [[0.21536524450517217, 0.2149550630034375], [0.20531475668058877, 0.20538858933077322], [0.1960348707450041, 0.1961001329514716], [0.19007455894781308, 0.18996970247136305], [0.18497748636461103, 0.18485620624829432], [0.18277327038399038, 0.18271265103600465]], [[0.22453719733612545, 0.22293232607709781], [0.21925312057200957, 0.2179603643417131], [0.21222278079103965, 0.2112692244567782], [0.20629627527332503, 0.2056333027462948], [0.20037325163351508, 0.1999637701932394], [0.19766326557705874, 0.19748005565358573]]], "n": 100, "means": [0.20243565597053015, 0.20198388804510597], "ci": [4.075965231556753e-05, 0.0008696440509634197], "delta": 0.0004517679254241617, "draws": 6000, "status": "supported"}}
```
