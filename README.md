# Does video measurement transfer to new scenes?

Independent evaluation study. Distillation improved the score on the original videos, but the teacher had seen them during training. Newly simulated scenes break that direct overlap. Both results belong in the comparison.

**Read the intervals by sampling unit.** Questions about the same video share a camera angle and scale reference. Resampling videos keeps those errors together. For a transfer decision, inspect the reverse direction too. Training on simulations produced a benchmark interval spanning zero. A useful simulator can still miss the cues needed on camera footage.

From the repository root, run `python -m pytest -q tests/test_core.py` with the project installed and pytest available. These CPU checks exercise the scoring logic. See the runs below for experiment requirements.

[Research guide](research/README.md) · [Paper draft](research/manuscript.md) · [Remote runs](research/REMOTE.md)

<p align="center"><i>Can a 4B vision-language model measure size, speed and acceleration from video?</i></p>


<p align="center"><img src="docs/figures/physics_effects.png" alt="Change of the score per comparison with 95% intervals, and score by setting and question type" width="100%"></p>

<p align="center"><b>Four-repo study:</b> <a href="https://github.com/guptaaditya746/physics-through-ai-eyes">Physics</a> · <a href="https://github.com/guptaaditya746/math-reasoning-detective">Math</a> · <a href="https://github.com/guptaaditya746/honest-ai">Honesty</a> · <a href="https://github.com/guptaaditya746/ai-score-predictor">Score prediction</a> · <a href="https://github.com/guptaaditya746/physics-through-ai-eyes/blob/main/STUDY_CONCLUSION.md">Conclusion</a></p>


**TL;DR.** On 158 questions about 24 videos, we found no clear gain from more frames, more pixels or extra context.
The base model scores about 0.44 of 1. When the known scale is a size, its typical answer is 14% to 46% too small.
Asking five times and taking the median gives a small gain, +0.035 [+0.009, +0.069]. The largest gain is distillation: +0.092. Its teacher had trained on all 24 videos, so we tested the model again on 600 new
simulated scenes that nobody had seen. **There the gain is still +0.065 [+0.041, +0.090].**
Training only on our own simulated scenes gives +0.294 on new scenes of the same kind, but no proven gain on the benchmark: +0.050 [−0.021, +0.117].

**Preparing for an interview?** Read [NOTES.md](NOTES.md): every idea with a picture, results, failures, questions
with answers.

## Results

Run `20261211-201417`, one H100 GPU, Code-as-World-VL-4B, no random sampling. The score is MRA (0 to 1, higher is better).

| Comparison, same 158 questions | Change | 95% interval, drawing questions (old) | 95% interval, drawing videos (new) | Strict check for few videos |
| :-- | --: | :-: | :-: | :-: |
| Distilled model instead of base | **+0.092** | [+0.041, +0.142] | **[+0.040, +0.148]** | [+0.031, +0.153] |
| Context shown (average of 6 settings) | +0.024 | [−0.021, +0.069] | [−0.031, +0.077] | [−0.039, +0.088] |
| 48 instead of 16 frames | +0.001 | [−0.030, +0.030] | [−0.023, +0.035] | [−0.032, +0.034] |
| 524k instead of 262k pixels per frame | +0.004 | [−0.015, +0.025] | [−0.009, +0.015] | [−0.009, +0.018] |

**Follow-up tests with rules fixed in advance (28 December 2026)**

![Follow-up tests](docs/figures/run3.png)

| Test | Change | 95% interval | Reading |
| :-- | --: | :-: | :-- |
| Distilled instead of base, 600 new simulated scenes | **+0.065** | [+0.041, +0.090] | More than the limit of +0.031, so the gain is not mostly leakage |
| Median of 5 random answers instead of 1 normal answer | **+0.035** | [+0.009, +0.069] | Promising, but 5 times the cost, and the strict check only just clears zero |
| Frames shuffled instead of in order | +0.006 | [−0.027, +0.047] | No sign that the model uses the order of the frames |
| Answers multiplied by one learned factor | +0.002 | [−0.003, +0.008] | Rescaling does not repair the too small answers |

### Does it measure, or does it copy?

![One scene: the base model repeats the given number](docs/figures/one_scene.gif)

*One simulated scene, picked because it shows the problem clearly. The base model repeats the given number. The distilled model answers exactly twice that number: closer, but a rough ratio, not a precise measurement.*

![How often the model repeats the given number](docs/figures/shortcut.png)

- **The base model repeats the given number in 21% of its answers** [18%, 25%]. That number is right in only 4% of the questions.
- **After distillation it copies less:** −5 points [−8, −2]. Its speed answers follow the true speeds better: rank correlation 0.85 instead of 0.55.
- This check was made after seeing the answers, so it was only a lead. The next test had its rule fixed first.

**The strict test: same video, other number.** If every length in a scene is 1.7 times larger, the video looks the same,
but the right answer is 1.7 times larger. We asked 300 new scenes both ways.

![What happens when the given number changes](docs/figures/number_test.png)

- **Confirmed: the base model copies.** It lands on the changed number in 15% of the scenes [11%, 19%]. It hits wrong numbers close by in under 1%.
- **Confirmed: the distilled model copies less,** −5 points [−9, −1].
- **But it also ignores the new scale more often.** Its answer stays the same in 55% of the scenes, against 37% for the base model.
  So distillation gives better scores, but not a model that truly measures with the given scale. (This part had no rule: it is a description.)

### Can it learn from simulated scenes alone?

The distilled model learned from a teacher that knew the test videos. So we trained a "clean" model without any teacher: only 2,576 of our own
simulated scenes, with exact answers.

![The clean model on simulated scenes and on the benchmark](docs/figures/clean.png)

- **It failed its rule.** On the 24 benchmark videos the gain is +0.050 [−0.021, +0.117]. The interval had to be above zero.
- **It did learn its own world:** 0.402 to 0.697 on 600 new simulated scenes, +0.294 [+0.269, +0.320]. No test scene was used for training.
- **This is a sim-to-real gap:** our scenes are simple shapes, and a gain there says little about richer videos. 9 of the 24 benchmark videos are simulations too, but not ours.
- **It is not proof of "no effect".** With 24 videos, anything from −0.02 to +0.12 fits the data.

Training curve and scores are also on a [Weights & Biases dashboard](https://wandb.ai/aditya_wandb/physics-through-ai-eyes) (private, needs the owner's login).

### Notes on the first table

- **Why two kinds of interval?** Questions about the same video are related. Drawing single questions treats them as
  independent. We now draw whole videos. The context intervals became wider, the pixel interval narrower. No conclusion changed.
- **One setting each.** Frames were compared with context and 262k pixels, pixels with context and 32 frames.
- **"No clear gain" is not "no effect".** A gain of up to about 0.035 from more frames, or 0.08 from context, would still fit the data.
- **Scores:** 0.437–0.451 with context, 0.408–0.435 without, 0.538 for the distilled model.
- **Distillation** is a real difference between two models on these questions. It is not proof of better physics on new
  videos, see [the audit](docs/overlap-audit.md).

<p align="center"><img src="docs/figures/quantiphy_sweep.png" alt="MRA against frames per question type with intervals over videos" width="100%"></p>

<sub>Score against frames. S = the known scale is a size, D = it is a speed or an acceleration; 2 and 3 = flat or 3D motion.
Bands draw whole videos.</sub>

Saved numbers and how to rebuild them: [results/](results/README.md).

## See it on one example

A **made-up** scene: a red ball rolls and gets faster. We are told one thing: the green box is 0.60 m wide.
How big is the ball, how fast is it, and what is its acceleration?

```mermaid
flowchart LR
    A["30 frames"] --> B["Find ball and box<br/>in pixels"]
    B --> C["Box: 61 pixels = 0.60 m<br/>1 pixel = 9.8 mm"]
    C --> D["Size, speed,<br/>acceleration"]
    D --> E["Compare with<br/>the truth: MRA"]
```

![Four of the 30 frames, the measured path, and the error of each answer](results/demo/scene.png)

| Question | From the frames | Measured | Truth | Score |
| :-- | :-- | --: | --: | --: |
| Diameter | 31 pixels × 9.8 mm | 0.305 m | 0.300 m | 1.0 |
| Average speed | 257.5 pixels in 2.9 s | 0.873 m/s | 0.880 m/s | 1.0 |
| Acceleration | speed of last step minus first step | 0.404 m/s² | 0.400 m/s² | 1.0 |

- **The ruler decides everything.** If we believe the box is 20% shorter, all three answers become about 20% too small
  and the average score falls to 0.77, although we tracked the ball just as well.
- **Two frames are not enough** for acceleration: we need two speeds, so three positions. That answer then scores 0.

**What the score can tell:** how close the numbers are, in percent, so metres and centimetres count alike.
**What it cannot tell:** why an answer is wrong (bad ruler, bad tracking or a guess), or whether it is too big or too small.
And this scene is plain geometry on a simple drawing. **It says nothing about what the vision model can do.**

## Try it in one minute

No download, no GPU, no AI model. It takes about 4 seconds after the install.

```bash
pip install -e ".[plots]"
python scripts/demo.py                    # the example above, then three checks
python scripts/demo.py --frames 2         # the same scene in 2 frames
python scripts/demo.py --scale-error -20  # the same scene with a wrong ruler
```

![Made-up checks: number of frames, wrong ruler, honest intervals](results/demo/checks.png)

- **Left:** with blurry positions, more frames help only if the method uses all of them.
- **Middle:** an error of the ruler goes straight into the score.
- **Right:** two equally good settings, 24 made-up videos. A 95% interval should contain the truth 95 times out of 100.
  Drawing questions reaches 76%, drawing videos 91%, the strict version 95%
  ([saved output](results/demo/demo.json)).

## Approach

- **Inference:** the model sees 16–48 frames and one question, and answers with one number. Strict answer parsing, with an
  opt-in mode that accepts a number without a unit.
- **Scoring:** our own re-implementation of the benchmark's MRA metric, with paired intervals over whole videos.
- **Distillation:** a LoRA adapter trained on 2,991 answers of another team's model
  ([ComTrackB](https://github.com/SuperCuteCC/ComTrackB)). No video of the validation set, or variant of one, was in our
  training set, but the teacher had trained on them ([loss curve](docs/figures/distill_training.png)).
  The questions are the benchmark's public test questions, labelled by the teacher. So this adapter must never be scored on that test set.
- **Follow-up tests (28 December 2026):** new simulated scenes with exact answers, shuffled frames and rescaled answers, with rules
  fixed in advance in [`cluster/NEXT_RUN_PLAN.md`](cluster/NEXT_RUN_PLAN.md). Parts of that plan are still open.

## Quick start

```bash
pip install -e ".[dev]"
ruff check . && pytest -q                 # 353 tests, CPU only; 2 are skipped
kedro run --pipeline=tracking             # pixels to speed as a small Kedro pipeline
python scripts/make_results.py --help     # rebuild the numbers and charts above
bash cluster/dry_run.sh                   # whole pipeline on CPU, tiny stand-ins (needs a prepared environment)
bash cluster/run_all.sh                   # the real run (one GPU, 80 GB or more)
```

## Layout

```
NOTES.md                       interview notes: ideas, results, limits, questions
src/physics_through_ai_eyes/   inference, MRA scoring, intervals, tracking, training, scene renderers
scripts/                       demo, results and charts
results/                       saved averages and intervals behind this page
tests/                         also check that the tables above match results/
cluster/                       run driver, paired comparisons, figure scripts
runs/20261211-201417/          scores, logs and figure data of the executed run (all four studies)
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
