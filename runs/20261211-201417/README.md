# Cluster run 20261211-201417

- **Run ID:** 20261211-201417
- **GPU:** NVIDIA H100 NVL
- **Date:** 2026-12-11 (run started; artifacts completed 2026-12-12)

## Copied

- `SUMMARY.md`, `summary_stdout.txt`, `status.tsv`, `plot_data.json`, and `run_all.out`.
- All run `*.log` files, preserving their paths; none required trimming under the 2 MB rule.
- All `plots/*.png` files, preserving their subfolders.
- Physics run `score.json`, `settings.json`, `inspection.json`, `inspection.md`, and training history JSON files.
- Math probe `report.json` and `report.md`, plus JSON metadata under `math/features/` and aggregate `honest-ai/{check,main,small}/deltas.json` metrics.

## Deliberately left out

- Model weights, adapters, and array files, including `.safetensors`, `.bin`, `.pt`, `.pth`, `.gguf`, `.npz`, and `.npy`.
- Datasets and videos, and all content under `data/`, `videos/`, or `distill/`; the per-run validation CSVs were also omitted.
- The distillation training set and any teacher or ComTrackB per-question material.
- Per-row prediction, journal, generation, and output dumps because they can contain questions, prompts, or generations.
- Archives and any single file over 5 MB after log trimming. No eligible file was skipped for size.
- Other files outside the requested artifact types.

Learning experiment on our own 158-row validation scorer; not an official competition score.
ComTrackB-based results are contaminated or teacher-derived and are labelled as learning experiments.

Secret scan: no matches requiring redaction.

## Repair note (2026-12-12)

14 files reached GitHub truncated to about 30 KB (a copy-tool size limit). Fixed:

- Removed the damaged logs: `env_honest.log`, `honest_main.log`, `honest_small.log`, `math_probe.log`, `physics_sweep.log`, `run_all.log`, `run_all.out`, `physics/distill_training_history.json`. The originals are still on the cluster.
- `SUMMARY.md` rebuilt from the intact `summary_stdout.txt` and `plot_data.json`.
- All `plots/*.png` redrawn from `plot_data.json`; added `physics_effects.png` and `honest_tradeoff.png` (`cluster/extra_figures.py`).
- Added `paired_compare.md` (`cluster/paired_compare.py`).
