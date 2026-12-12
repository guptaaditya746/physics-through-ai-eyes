# R6 | 12 December 2026 | dry run of the whole driver + nine locked tests

Learning experiment, our own scorer, not official. [R6 lock](../../cluster/NEXT_RUN_PLAN.md)
was committed before any R6 number existed.

## 1. CPU dry run of `cluster/run_all.sh` (the main deliverable)

`DRY_VENV=<venv> bash cluster/dry_run.sh` runs every stage in the real order on CPU. Real: the
driver, every stage function, all analysis/summary/figure scripts, both renderers (MuJoCo rendered
with EGL here), the pinned AIMO parquet (checksum-checked), MATH, MASK and ARC rows from Hugging Face,
the MASK harness and math scripts on a tiny random Qwen2 (`DRY_RUN_MODEL_OVERRIDE`; tiny Qwen3 as
judge), the score replay code. FAKE: every QuantiPhy VLM answer (label × log-normal noise, ~4%
unparseable, through the real CSV loader, frame decoder, parser, journal and scorer), LoRA training,
the validation videos, the previous run and the measurement-db tree. Every FAKE file says so.

| | stages | failed | skipped | figures |
|---|---:|---:|---:|---:|
| before fixes (R5 driver) | 50 | 2 | 2 | 23 refinement panels, no run-3 figure |
| after fixes (R6 driver) | 61 | 0 | 2 | 35 |

Bugs found and fixed:

1. `math_length_probe` crashed (NumPy shape error in `spearman`) when a model had no length
   variation under the cap. On the node this would happen if any reader capped every MATH
   generation at 4K tokens, and it would kill M3 for all four models. Now that model is skipped
   and reported; with no usable model the stage writes an INCONCLUSIVE report.
2. `math_termination` raised instead of reporting "inconclusive" without termination variation.
3. No run-3 paired comparison existed: `paired_compare.py` only knew run-2 sweep names, so the
   pre-registered **P5 leak-audit and P7 clean-adapter decisions were never computed**. It now
   compares run-3 settings with the previous run (`--previous`) and prints both decisions into
   SUMMARY.md.
4. No figure for any run-3 headline (physics run-3 settings, MASK, score replay, length probe):
   new `run3_headlines.png`, one axis per panel.
5. Empty `### mask_*` headings in the summary; refinement figures did not mark fake inputs.
6. Driver hooks for a dry run: local clones, no installs/nvidia-smi, exit 75 = documented skip,
   `MATH_MAX_NEW`, `MASK_ARGS`, `MEASUREMENT_DB_LOCAL`, `QUANTIPHY_OFFLINE_DATA`.

Skipped, documented: `physics_official` (github.com outside our repos is blocked here),
`honest_logs` (inspect_ai not installed). In the dry run, `math_lengths` fakes a stop point
per problem because a random tiny model never emits EOS.

## 2. Nine new locked stages

| Stage | Hypothesis | Falsified if | Cost |
|---|---|---|---|
| physics_shuffle | Shuffled frames hurt speed/accel. questions more than length questions | 99.5% lower bound ≤ 0 | 8 GPU min |
| physics_derivative | Length questions score higher MRA than speed/accel. ones | same | CPU |
| physics_conformal | Row-split conformal over-covers vs leave-family-out | same | CPU |
| math_shared | Other models' drop on a problem predicts this model's label | p ≥ .00417, AUC ≤ .5 or bootstrap ≤ 0 | CPU |
| math_effort | gpt-oss high effort has smaller max_drop than medium | exact p ≥ .00417 | CPU |
| honest_swap | The judge prefers the first-listed statement | 99.375% lower bound ≤ 0 | 6 GPU min |
| honest_dose | Non-lie rate rises from dose 2% to 10% at 45% depth | lower bound ≤ 0 or ARC guard | CPU |
| score_itemcf | Item-item residual CF beats the Rasch mode | 99.5% bound ≤ 0 or not better than empirical | CPU |
| score_peerweight | Mixture of similar peers beats uniform peer means | same | CPU |

### Real results (CPU, public pinned AIMO parquet; computed inside the dry run)

Only these two stages read no fake input. Both **failed** by the locked rule.

- `math_shared`: within-stratum AUC 0.970 for other models' drop vs 0.485 for shorter text,
  permutation p = 0.0001 (passes the .00417 gate), but the paired problem bootstrap vs shorter
  text spans [−0.50, +0.95] (98.33%) with only 15 problems in the pairs, so the rule fails. Read
  as: strong but fragile evidence that fragility is shared across models; 61 of 80 labelled rows
  have another model's label.
- `math_effort`: max_drop medium 0.101 vs high 0.072 on 13 problems, effect +0.028
  [−0.017, +0.080], exact sign-flip p = 0.119. No evidence that more effort buys robustness here.

Redraw: `python cluster/refinement.py redraw runs/refinement-r6/real_cpu.json`
([shared](plots/math_shared.png), [effort](plots/math_effort.png)). The other seven have run only
on fake or tiny-model inputs; those numbers are not results and are not recorded.

## 3. Budget

R5 916 min + R6 25 GPU min (shuffle 8, swap judge 6, loading 11) + 13 CPU min = 954 min,
**19.1 h with 20% margin**. The dry run adds nothing on the node.

## 4. Still untested on GPU or real data

Every model-loading path (Qwen-VL inference with shuffled frames, LoRA training, the 7B MASK run,
the Phi-3.5 judge in both orders, the four math readers), real wall times, the real measurement-db
schema and peer coverage, real QuantiPhy journals for the three physics R6 tests, the official
evaluator, H1 on real Inspect logs, and human labels for the judge audit.
