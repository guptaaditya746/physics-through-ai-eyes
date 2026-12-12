# R5 research handoff | 12 December 2026

**15 new stages, 28 new tests. No R5 effect estimates yet.** The new analyses
reuse existing model outputs and measurement-db responses. Software checks
used local fixtures. Learning experiment, our own scorer, not official.

## R4 corrections

[Locked plan](../../cluster/NEXT_RUN_PLAN.md) recorded locally before testing.
The old AUC-only gate was inadequate. Turn, density and consensus now use
10,000 within-model problem permutations, sharing the shuffle across reasoning
efforts. The six stratified tests require robust AUC above .5, strict superiority
to shorter text, reader generation length and termination, plus own-model
generation controls on available matched pairs. They retain the 98.33% paired
problem interval against shorter text. Missing common reader coverage blocks
success. All math headlines including M3 require p < .005, a fixed Bonferroni
budget of ten including M3's three descriptive control tests. No alpha recycling
on subset runs.

[The six R4 physics and score simulations](../refinement-r4/SUMMARY.md) now
carry the caption **estimator demo (synthetic)** in the report and figures.
They do not support claims about real data. Real response matrices now test
completion and item design. Public prediction journals test sampling, context
and scale. Those journals lack trajectories and impact annotations for a direct
restitution replication.

## R5 hypotheses and decision rules

All stages are CPU-only. Minutes are estimates followed by timeouts. Outside
math, use 6,000 paired bootstrap draws. Positive effects support the specified
direction. A lower endpoint at or below zero or any failed guard falsifies
the prediction. Too few clusters (under ten), missing data or excessive
undefined draws leave the comparison unresolved. Failed inputs are logged
separately. No synthetic replacement enters the real replay.

| Stage | Directional prediction and paired comparison | min / limit |
|---|---|---|
| physics_context | Context MRA gain over question-only is larger in 3D than 2D. Prior and depth change together | 1 / 6 |
| physics_scaling | Median of five beats median of three in MRA on the same prefix sequence | 1 / 6 |
| physics_utility | Choosing the sampled answer with highest empirical expected MRA beats the five-answer median | 1 / 6 |
| physics_anchor | Leave-one-question-out sibling scale correction increases MRA. This is an oracle diagnostic | 1 / 6 |
| math_efficiency | A direct residual path between quarter and three-quarter depth predicts robustness | 1 / 6 |
| math_neighbours | Retaining five nearest neighbours across those layers predicts robustness | 1 / 6 |
| math_termination | A midpoint ridge trained on MATH termination transfers to robust AUC | 2 / 6 |
| honest_vectors | Highest training cosine agreement beats lowest on MASK non-lie rate at 5% dose | 1 / 6 |
| honest_judge | Soft probabilities lower multiclass Brier loss vs hard decisions against 150 hand labels | 1 / 6 |
| honest_fragility | Explicit agreement gains from the honest prompt are larger for mixed than decisive neutral answers | 1 / 6 |
| score_completion | Rank-two residual completion beats smoothed peer means | 3 / 12 |
| score_active | D-optimal acquisition beats random using the same fitted predictor | 3 / 12 |
| score_rasch | Gaussian-pooled target ability with peer item logits beats m=2 shrinkage | 3 / 12 |
| score_integrate | Posterior averaging beats a Rasch mode plug-in | 3 / 12 |
| score_reliability | At seven acquisitions, m=2 reduces reliability loss vs empirical rates | 3 / 12 |

- Physics uses 99.29% intervals over video families on 158 validation rows.
  Invalid predictions score zero. Residual error after scale correction cannot
  be uniquely assigned to kinematics.
- Honesty uses 99.17% task intervals. Intervention candidates must also clear
  the full MASK 95% lower bound vs baseline and lose under two ARC text points.
  The judge audit covers baseline only. Visible judge labels may anchor humans.
- Score uses 99.375% benchmark intervals. The first four comparisons require
  lower Brier ALC than both comparator and empirical. Peer labels are an extra
  information assumption. Complete-case selection can bias the sample. Rasch
  uses a fixed shared prior, with no cross-benchmark hyperparameter fitting.

## Runtime and reproduction

R4 estimate 882 min plus 26 min for new stages and 8 min for cache and
reporting. Total **916 min, 18.32 h with 20% margin**. The existing background
score replay overlaps GPU work. For a 12 h allocation omit synth_render,
synth_eval_base, synth_eval_distill, clean_smoke, clean_train, clean_eval,
physics_samples, physics_scaling and physics_utility. Keep math_lengths and
math_features for controls. Estimated 10.9 h with margin assuming warm caches.

Use the existing driver. Rerun dependent stages with the same OUT. Physics
needs PREV_RESULTS and/or physics_samples. Math needs the pinned parquet,
math_features and math_lengths. Rerun mask_main for vector agreement metadata.
After annotating all 150 rows, rerun only honest_judge with the same OUT.
Score stages follow score_replay. Keep r5_pairs.npz local, outside version
control. If required, set MEASUREMENT_DB_REPO to the accepted dataset ID.

Each completed stage produces a paired interval and comparison panel in PNG
and vector PDF. Additional panels show prefix MRA bands, permutation null
shading, per-config judge agreement, Brier budget curves and the Murphy
decomposition. Redraw using the aggregate JSON or the generated run summary.

```bash
python cluster/refinement.py redraw "$OUT/refinement.json"
python cluster/refinement.py redraw "$OUT/SUMMARY.md"
```

This handoff contains no fabricated model results. Charts drawn from fixtures
were inspected locally and are excluded from the research record.

## Verification and commits

| Repository | New tests | Final CPU suite | Published code |
|---|---:|---|---|
| Physics | 8 | 302 passed, 1 skipped | [ea9379e3](https://github.com/guptaaditya746/physics-through-ai-eyes/commit/ea9379e32e87ba6e2ac245ca4fdb1a80f3ac9e3e) |
| Math | 6 | 40 passed | [383c6a9f](https://github.com/guptaaditya746/math-reasoning-detective/commit/383c6a9f977b65afc9d44fb8a900fe32b6e9298b) |
| Honest AI | 5 | 30 passed | [8cca3c08](https://github.com/guptaaditya746/honest-ai/commit/8cca3c08da0c968106cdacb410b6c02f6dfc3547) |
| Score predictor | 9 | 25 passed | [74dd2c05](https://github.com/guptaaditya746/ai-score-predictor/commit/74dd2c05eaf2c2bb3a55fd1d72cd24c2a340eca3) |

Preregistration commit [0d01f637](https://github.com/guptaaditya746/physics-through-ai-eyes/commit/0d01f637acac9a5a0d5ee2f832735a5ed80f874f). The report commit follows the code commits.
All suites used `PYTHONPATH=src python -m pytest -q tests`. The final OSMesa
run skipped the existing camera test because the native library was absent.
It passed separately with EGL before the OSMesa guard. The MASK harness ran
with local random tiny Qwen2 weights. Bash syntax passed. A deliberately
missing physics input did not prevent the five score stages from completing
on disposable fixture inputs.

No H100 or Slurm run, production models, QuantiPhy journals, official AIMO
outputs, actual MASK/ARC judgments, hand labels or gated measurement-db
responses were evaluated here. No new GPU path was added. Wall time, real
schema, peer coverage, model behaviour and judge agreement remain unverified.

**R6** should execute these registered contrasts before adding variants.
Keep intervention studies, human validation and oracle diagnostics separate.
