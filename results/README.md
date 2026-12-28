# Results

Every result in `README.md` and `NOTES.md` comes from a file here. The files hold **averages and intervals only**:
no questions, no answers, no video names, no rows.

| File | What it holds | Rebuild with |
|---|---|---|
| `scores.json` | Score, invalid answers and typical error of all 18 tested settings | `python scripts/make_results.py --validation-csv FILE` (4 s) |
| `paired_intervals.json` | Every comparison with three intervals: resampling questions, resampling videos, and a strict one for few videos | same |
| `distillation.json` | Size of the training set, steps, hours, loss | same |
| `run3_20261228.json` | New simulated scenes, shuffled frames, rescaled answers, median of five answers | `python scripts/run3_summary.py --help` (needs the saved answers); charts: `scripts/plot_run3.py`, `scripts/plot_samples.py` |
| `run3_followups_20261228.json` | Three follow-ups with rules fixed in December; none met its rule | `python cluster/refinement.py NAME OUT ...` (needs the saved answers) |
| `shortcut_20261228.json` | How often each model repeats the given number, and rank correlation with the truth | `python scripts/shortcut_summary.py --help` (needs the saved answers); chart: `python scripts/plot_shortcut.py` |
| `number_test_20261228.json` | The same 300 scenes asked with the real and with 1.7 times larger numbers: copying, other reactions, score | `python scripts/number_test.py --help` (needs the saved answers); chart: `python scripts/plot_number_test.py` |
| `clean_20261228.json` | The model trained only on our own simulated scenes, against base and distilled, on the benchmark and on 600 new simulated scenes | `python scripts/clean_summary.py --help` (needs the saved answers); chart: `python scripts/plot_clean.py`; dashboard: `python scripts/log_wandb.py` |
| `demo/` | Output of the demo. **Made-up scenes, no AI model** | `python scripts/demo.py --out results/demo` (4 s) |

**Origin.** The first three files are computed from the saved GPU run of 11 December 2026 in
[`runs/20261211-201417/`](../runs/20261211-201417/README.md). No model was run again.
`by_question` in `paired_intervals.json` repeats the intervals of
[`paired_compare.md`](../runs/20261211-201417/paired_compare.md), made by the same code.

`run3_20261228.json` comes from new GPU runs on 28 December 2026 (one 20 GB slice of an A100).

**One public file is needed.** The saved scores do not say which video a question belongs to. That link is in
`validation_dataset.csv` (40 KB) of
[PaulineLi/QuantiPhy-validation](https://huggingface.co/datasets/PaulineLi/QuantiPhy-validation) (CC BY 4.0).
Download it yourself; it is not stored here. The script stops if the question types of the 158 rows do not match.
Its checksum is saved in `paired_intervals.json`. We also compared it once with the item numbers, videos and scores
listed in the 18 inspection files of the run: every listed item matched.

**The three intervals**

| Name | What is drawn again and again | Use |
|---|---|---|
| `by_question` | single questions | the old method, too optimistic when questions share a video |
| `by_video` | whole videos, inside each question type | the main interval now |
| `by_video_strict` | nothing: standard error between videos × Student t | a check, because there are only 6 videos per question type |

`p` is two-sided. With 10,000 draws it cannot be smaller than 0.0001.
