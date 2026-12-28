# Interview notes: Physics Through AI's Eyes

Short notes for revision. The [README](README.md) shows the project. This file explains it.
Every result comes from a file in [results/](results/README.md). Settings come from the code. Numbers from **made-up scenes** are marked.

**Contents:** [1 Project](#1-the-project-in-five-sentences) · [2 Pipeline](#2-the-pipeline-in-one-picture) ·
[3 Key ideas](#3-key-ideas) · [4 Results](#4-results-including-the-failures) · [5 Limits](#5-limits) ·
[6 Questions](#6-interview-questions) · [7 Interview kit](#7-interview-kit) · [8 Code to explain](#8-functions-to-explain-line-by-line)

## 1. The project in five sentences

1. I tested whether a small vision-language model (4B) can measure size, speed and acceleration from a video.
2. I ran it on 158 public questions about 24 videos, with 12 combinations of frames, pixels and context, and scored it with my own version of the benchmark metric.
3. The base model scores about 0.44 of 1, and more frames, more pixels or extra context gave no clear gain.
4. Training on another model's answers gave +0.092, but my audit showed that this teacher had trained on all 24 validation videos. On 600 new simulated scenes that nobody had seen, the gain was still +0.065. A model trained only on my own simulated scenes gained a lot there, but not provably on the benchmark.
5. I later recomputed all intervals over whole videos, because questions about one video are not independent; no conclusion changed.

## 2. The pipeline in one picture

```mermaid
flowchart LR
    A["Video"] --> B["Pick 16, 32<br/>or 48 frames"]
    Q["Question,<br/>known scale,<br/>distances"] --> C["Vision-language<br/>model, 4B"]
    B --> C
    C --> D["Text answer"]
    D --> E["Parser: one number,<br/>right unit"]
    E --> F["MRA score<br/>per question"]
    F --> G["Average of<br/>4 question types"]
    G --> H["Compare settings:<br/>paired interval<br/>over videos"]
```

The parser accepts one number with the right unit. In the runs of the table below it also accepts a number without a unit.

## 3. Key ideas

### 3a. What the model sees

```mermaid
flowchart LR
    A["System text:<br/>answer with one<br/>number and unit"] --> E["Model"]
    B["Frames with<br/>their times"] --> E
    C["Context, optional:<br/>one known size or speed,<br/>camera distances"] --> E
    D["Question"] --> E
    E --> F["One short answer"]
```

- **Context** is the one real-world fact that makes the task solvable, for example the width of an object. My first prompt forgot it. I found that by reading the code, not by looking at the score.
- **Question types:** S = the known fact is a **s**ize, D = it is a speed or an acceleration (**d**ynamic). 2 = flat motion, 3 = 3D motion.
- **Greedy decoding:** the model always takes its most likely next token. So there is no random sampling, but also only one answer per question.
- **Pixels:** 262k means at most 262,144 pixels per frame, about 512 × 512.

### 3b. From pixels to metres

```mermaid
flowchart LR
    A["Known object<br/>0.60 m = 61 pixels"] --> B["Scale<br/>9.8 mm per pixel"]
    B --> C["Size<br/>pixels x scale"]
    B --> D["Speed<br/>pixels x scale<br/>divided by time"]
    D --> E["Acceleration<br/>change of speed<br/>divided by time"]
```

![Made-up scene: frames, path, errors](results/demo/scene.png)

- **Made-up scene, no AI model:** plain geometry finds 0.305 m, 0.873 m/s and 0.404 m/s². The truth is 0.300, 0.880 and 0.400.
- The scale multiplies **every** answer. A ruler that is 20% wrong makes all answers 20% wrong.
- This only works if the ball and the ruler are equally far from the camera. In 3D, something twice as far away looks half as big. That is why 3D questions also give distances.
- A video alone has no metres. A toy car nearby and a real car far away can look the same.
- **I do not know how the vision model works inside.** Nobody forces it to do these steps.

### 3c. MRA: how close is the number?

MRA = mean relative accuracy. Take the error in percent. Count how many of ten limits it stays under. The limits are 90%, 80%, ... 20%, 10% and 5%.

![MRA is a staircase](docs/figures/mra_steps.png)

- **Example:** 14% too small stays under 8 of the 10 limits, so the score is 0.8.
- **Relative** means that a 10% error counts the same for an ant and a truck.
- The final score is the plain average of the four question types, so a type with few questions counts as much as a big one.
- No answer, or the answer 0, scores 0. An earlier version dropped such rows and made the score look better.
- The size of the answer counts, the sign does not.

### 3d. The sweep: change one thing at a time

![Score against frames](docs/figures/quantiphy_sweep.png)

- 3 frame counts × 2 resolutions × with or without context = 12 settings. All answer the same 158 questions.
- The lines are flat. This fits two stories: the model already sees enough, or it cannot use what it sees. **The sweep cannot tell them apart.**
- **Made-up check:** for a smooth motion, geometry gets a good acceleration from 3 frames (0.88 with positions off by about 4 pixels). 30 frames help only if the method uses all of them (0.96), and hurt if it uses only the first and the last step (0.46).

![Made-up checks](results/demo/checks.png)

### 3e. Paired bootstrap

```mermaid
flowchart LR
    A["Setting A and B<br/>on the same<br/>questions"] --> B["Difference<br/>per question"]
    B --> C["Draw again with<br/>replacement,<br/>10,000 times"]
    C --> D["Middle 95%<br/>of the averages"]
```

- **Paired:** some questions are hard for both settings. The difference per question removes this shared part.
- **Bootstrap:** I cannot collect new questions, so I draw again from the ones I have and look at how much the average moves.
- **Reading it:** if the interval contains zero, I cannot say which setting is better.

### 3f. Clustered bootstrap: draw whole videos

```mermaid
flowchart LR
    A["158 questions"] --> B["24 videos,<br/>3 to 13 questions each"]
    B --> C["6 videos per<br/>question type"]
    C --> D["Draw videos,<br/>keep all their<br/>questions"]
    D --> E["More honest<br/>interval"]
```

- **Why:** if the model gets the scale of a clip wrong, all questions on it suffer together. Ten questions on one video are not ten independent facts.
- **Made-up test** with two equally good settings: 95% intervals over questions contain the truth only 76% of the time. Over videos it is 91%. Not perfect, because 6 videos per type are few.
- **The strict version** uses the standard error between videos and a Student t factor. It reaches 95% in the same test.
- **Not always wider:** the pixel interval became narrower. With few videos, the estimate of the uncertainty is itself uncertain.

### 3g. Distillation with LoRA

```mermaid
flowchart LR
    A["Teacher: another<br/>team's model"] --> B["3,289 answers,<br/>not ground truth"]
    B --> C["Remove families of<br/>validation videos:<br/>2,991 left"]
    C --> D["Train a small LoRA<br/>adapter on our<br/>base model"]
    D --> E["Student: +0.092"]
```

- **Distillation** here means: the student learns to copy the teacher's final answers. It does not learn from the teacher's probabilities.
- **LoRA:** the big model stays frozen. Small extra matrices (rank 16, 32.5 million numbers) are trained.
- **Answer-only loss:** only the tokens of the answer count. The question and the video are input.
- **The run:** 1 epoch, 374 steps, 2.5 hours. The loss fell from 2.19 to 1.01 (average of the first and last 5 steps).

![Training loss](docs/figures/distill_training.png)

### 3h. Data contamination: how the audit went

```mermaid
flowchart TB
    A["Published teacher scores 0.737<br/>on our 158 questions, base 0.425"] --> B["Too good?<br/>Compare video names"]
    B --> C["All 24 validation videos are<br/>in the teacher's training pool"]
    C --> D["We remove these videos and their<br/>variants from OUR training set"]
    D --> E["Our student gains +0.092"]
    E --> F["But the labels come from a teacher<br/>that trained on the validation videos"]
    F --> G["Not a clean gain"]
    G --> H["New test: 600 simulated scenes<br/>that nobody has seen"]
    H --> I["Gain +0.065:<br/>mostly not leakage"]
```

- **Families:** some videos exist in variants, such as a cut-out version of the same scene. I removed 298 questions by family, not only by exact name. Without this, variants of validation scenes would stay in the training set.
- **What is clean:** the student never trained on a validation video or a variant.
- **What is not clean:** the teacher did. Its knowledge can pass on through its answers. The benchmark score alone cannot say how much of the +0.092 this explains.
- **The clean test (28 December 2026):** both models answered 600 questions about 600 simulated scenes with exact answers. Base 0.402, distilled 0.467: **+0.065 [+0.041, +0.090]**.
- **The rule was fixed two weeks before:** below a third of +0.092 (+0.031), I would have called the gain mostly leakage. The whole interval is above that limit.
- **What it does not show:** the exact share of leakage. +0.065 and +0.092 come from different videos, so their difference is not "the leaked part".
- **Remaining warning:** the 2,991 training questions are the benchmark's public test questions. Never score this adapter on that test set.
- The teacher's labels were also model answers, so the audit does not say that it saw the correct answers.

### 3i. Bias or noise?

```mermaid
flowchart LR
    A["Answers scatter<br/>around the truth"] --> B["Noise: averaging<br/>several answers helps"]
    C["Answers are mostly<br/>too small"] --> D["Bias: averaging<br/>does not help,<br/>rescaling might"]
```

- Checked on 28 December 2026: rescaling did not help, see [4](#4-results-including-the-failures).
- Averaging helped a little: the median of five answers gives +0.035. This fits some noise on top of the bias, but one random answer alone was also a bit better, so it is not proof.
- For S2 and S3 the typical (median) answer is 14% to 46% too small, depending on the setting. For D2 and D3 there is no such clear pattern: from 23% too small to 14% too large.

### 3j. Does it measure, or does it copy?

Every question gives one known number, for example the speed of another object. A lazy model can simply repeat it.

```mermaid
flowchart LR
    Q["Given: green box 7.57 cm/s<br/>Asked: speed of the white box"] --> M["Measure:<br/>compare both motions"]
    Q --> C["Copy:<br/>repeat 7.57"]
    M --> T["about 17 cm/s"]
    C --> F["7.57 cm/s, wrong"]
```

![One scene](docs/figures/one_scene.gif)

*One simulated scene, picked because it shows the problem clearly. The base model repeats the given number. The distilled model answers exactly twice that number: closer, but a rough ratio, not a precise measurement.*

![How often the model repeats the given number](docs/figures/shortcut.png)

- **Copying:** the base model repeats the given number in 21% of its answers [18%, 25%], but the number is right in only 4% of the questions. If the given and the asked quantity are of the same kind, it copies 44%.
- **After distillation:** 16%, a drop of 5 points [−8, −2].
- **Rank correlation** asks: are the faster objects also called faster? For speeds it rises from 0.55 to 0.85. For lengths it was already 0.91.
- **A possible link:** copying needs no motion at all. It may be one reason why shuffled frames did not matter. I did not test this link.
- **Careful:** I looked for this after I saw the answers. So I wrote a rule first, and then ran the next test on new scenes.

**The strict test: same video, other number**

```mermaid
flowchart LR
    V["Same video"] --> A["Given: box is 10 cm<br/>Truth: ball is 20 cm"]
    V --> B["Given: box is 17 cm<br/>Truth: ball is 34 cm"]
    B --> M["34 cm: measures"]
    B --> C["17 cm: copies"]
    B --> I["20 cm again:<br/>ignores the scale"]
```

*Made-up numbers, to show the idea.*

A video has no scale of its own: a small near scene and a big far scene look the same. Only the given number sets the scale. So if the number grows 1.7 times, the right answer must also grow 1.7 times.

![What happens when the given number changes](docs/figures/number_test.png)

| 266 of 300 new scenes (copying would be wrong there) | Base | Distilled |
| :-- | :-: | :-: |
| Lands on the changed number | 15% [11, 19] | 10% [6, 14] |
| Lands on wrong numbers close by | under 1% | under 1% |
| Grows about 1.7 times without copying | 15% | 12% |
| Stays the same | 37% | 55% |

- **Rule 1, passed:** the base model copies. **Rule 2, passed:** the distilled model copies less, −5 points [−9, −1].
- **The surprise:** more than half of the distilled answers do not react to the scale at all. It seems to give a usual size or speed for such a scene. That gives good scores when the scene is usual.
- **The score shows it too:** with the changed numbers it falls from 0.400 to 0.334 (base) and from 0.453 to 0.382 (distilled).
- **Careful:** the two rules cover only copying. The "stays the same" part is a description, on simulated scenes, with a tolerance of 15%.

### 3k. Learning from simulated scenes alone

```mermaid
flowchart LR
    A["2,576 simulated scenes<br/>with exact answers"] --> B["LoRA adapter<br/>322 steps, 2 hours"]
    B --> C["New scenes of<br/>the same kind"]
    B --> D["24 benchmark<br/>videos"]
    C --> E["+0.294:<br/>learned"]
    D --> F["+0.050, interval<br/>contains zero:<br/>not proven"]
```

![The clean model on simulated scenes and on the benchmark](docs/figures/clean.png)

| Clean model minus base | Base | Clean | Change |
|---|--:|--:|:-:|
| 600 new simulated scenes | 0.402 | 0.697 | +0.294 [+0.269, +0.320] |
| **Benchmark, 32 frames (this one decides)** | 0.447 | 0.496 | **+0.050 [−0.021, +0.117]** |
| Benchmark, 16 frames | 0.443 | 0.462 | +0.020 [−0.036, +0.077] |

- **Why "clean"?** No teacher and no benchmark video in the training. A gain could not come from leaked answers.
- **The rule was fixed first:** the 95% interval on the benchmark must be above zero. **Not met.**
- **Sim-to-real gap:** the model learns what my renderer draws. The benchmark has other objects, backgrounds and cameras. 9 of its 24 videos are simulations too, but richer ones than mine.
- **Against the distilled model** on the benchmark: −0.042 [−0.112, +0.025]. I cannot say which one is better there.
- **Leak check:** I compared the video files. No scene was used for both training and testing.
- **Time set the size:** I planned 3,000 scenes and used 2,576, because that fitted into the job. I decided this from the speed, not from a score.
- **On W&B:** the [dashboard](https://wandb.ai/aditya_wandb/physics-through-ai-eyes) (private) has the training curve. The loss was flat after about 30 steps, while the test on simulated scenes shows a big gain. So judge by the test, not by the loss.

## 4. Results, including the failures

![What changes the score](docs/figures/physics_effects.png)

| Comparison, same 158 questions | Change | Drawing questions (old) | Drawing videos (new) | Strict |
|---|--:|:-:|:-:|:-:|
| Distilled model instead of base | +0.092 | [+0.041, +0.142] | [+0.040, +0.148] | [+0.031, +0.153] |
| Context shown (average of 6 settings) | +0.024 | [−0.021, +0.069] | [−0.031, +0.077] | [−0.039, +0.088] |
| 48 instead of 16 frames | +0.001 | [−0.030, +0.030] | [−0.023, +0.035] | [−0.032, +0.034] |
| 524k instead of 262k pixels per frame | +0.004 | [−0.015, +0.025] | [−0.009, +0.015] | [−0.009, +0.018] |

| Model | Average | S2 | D2 | S3 | D3 |
|---|--:|--:|--:|--:|--:|
| Base, context, 32 frames | 0.447 | 0.425 | 0.430 | 0.355 | 0.577 |
| Our distilled model, same setting | 0.538 | 0.453 | 0.481 | 0.564 | 0.655 |
| Published teacher (contaminated) | 0.737 | 0.744 | 0.757 | 0.733 | 0.715 |

**What worked**
- **Accepting a number without a unit:** 0.271 to 0.425, and rejected answers fell from 65 to 6. The model knew an answer but did not write "m". This is a change of the measurement, not a better model.
- **Stable numbers:** two number formats on the GPU give 0.425 and 0.424.

**Follow-up tests of 28 December 2026** (rules fixed before the run, numbers in `results/run3_20261228.json`)

![Follow-up tests](docs/figures/run3.png)

| Test | Before | After | Change | Rule |
|---|--:|--:|:-:|---|
| Distilled model on 600 new scenes | 0.402 | 0.467 | +0.065 [+0.041, +0.090] | above +0.031: **not mostly leakage** |
| Median of 5 random answers | 0.445 | 0.480 | +0.035 [+0.009, +0.069] | no pass limit was fixed: **promising** |
| Shuffled frames | 0.443 | 0.448 | +0.006 [−0.027, +0.047] | motion questions must lose more than size questions: **not met** |
| Answers × one factor | 0.447 | 0.448 | +0.002 [−0.003, +0.008] | interval above zero: **not met** |
| Answers × factor per question type | 0.447 | 0.439 | −0.007 [−0.017, +0.001] | same: **not met** |

- **New scenes:** the gain shows in all four question types and for sizes, speeds and accelerations.
- **Median of five** ([chart](docs/figures/samples.png) below): the model answers five times with some randomness, and I take the middle answer.
  - It beats one normal answer. The strict check for few videos only just clears zero [+0.000, +0.070].
  - One random answer alone already scores +0.021 [−0.017, +0.068], so I cannot say how much the averaging itself adds.
  - Two planned follow-ups failed: five answers are not clearly better than three, and choosing the answer with the best expected score does not beat the median.
  - My December code drops answers of 0 and gives +0.040. I report the stricter number.

![Ask five times](docs/figures/samples.png)

- **Shuffled frames:** I see no sign that the model uses the order of the frames. With 24 videos, a small effect could be missed.
- **Rescaling:** the best single factor is about 1.01. The answers are too small for some types and not for others, and the factors learned on some videos do not fit the next ones.

**What did not work**
- **Context:** better in all 6 settings, but every interval contains zero. The 6 settings share the same questions, so "6 of 6" is not strong evidence.
- **More frames, more pixels:** flat.

**Mistakes I found and fixed**
- **Intervals over questions** instead of videos. Now both are reported.
- **"Perception is not the bottleneck"** was too strong. I only showed that more frames and pixels gave no clear gain.
- **"The model answers 15–45% too small"** is true only for S2 and S3.
- **A bug in the acceleration formula:** it divided by the whole time, not by the time between the two speeds. With three frames the result was half of the truth. A test with a known answer now covers it. No reported score used it.

## 5. Limits

- **Small data:** 158 questions, 24 videos, 6 per question type. Only large effects can be seen.
- **One model, one prompt, one run per setting, one training seed.** The intervals cover the choice of videos, not a new training run.
- **My own scorer**, not the official one. Do not compare the numbers with a leaderboard.
- **The +0.092 is contaminated.** The clean number is +0.065, but it comes from simple simulated scenes. The model trained only on such scenes has no proven gain on the benchmark videos.
- **Nothing here explains why the model fails.** I saw what does not help.
- **The demo is plain geometry** on simple drawings. It says nothing about the model.
- **Not all is mine:** the training recipe and the teacher answers come from [ComTrackB](https://github.com/SuperCuteCC/ComTrackB), the metric and questions from QuantiPhy. See [NOTICE.md](NOTICE.md).

## 6. Interview questions

Answer out loud in under 90 seconds, then open the model answer. Do not learn them by heart: the next question is usually "why?".

**1. What problem does this solve?**
<details><summary>Model answer</summary>

Vision-language models describe videos well. I wanted to know if a small one can also measure: how big, how fast, how strong is the acceleration. That needs a scale, time and some physics. I tested one 4B model on 158 public questions and checked what changes its score.

</details>

**2. What did you find?**
<details><summary>Model answer</summary>

The base model scores about 0.44 out of 1. More frames, more pixels and extra context gave no clear gain. Training on another model's answers gave plus 0.092, but that teacher had trained on the validation videos. So I tested both models on 600 new simulated scenes. The gain there was plus 0.065, so most of it does not look like leakage.

</details>

**3. How can you get metres from a video at all?**
<details><summary>Model answer</summary>

You need one known real-world fact. If a box is 0.60 metres and covers 61 pixels, one pixel is about 9.8 millimetres. Then a movement in pixels becomes metres, and with the frame times it becomes speed. It only works directly if both objects are at the same distance from the camera.

</details>

**4. Explain the metric.**
<details><summary>Model answer</summary>

Mean relative accuracy looks at the error in percent. There are ten limits, from 90 down to 5 percent. The score is the share of limits that the error stays under. An error of 14 percent scores 0.8. It gives part of the points for a close answer, and it works for small and large objects.

</details>

**5. What does the metric hide?**
<details><summary>Model answer</summary>

It does not show the direction of the error. So I also looked at the median ratio of prediction to truth. For questions where the scale is a size, the typical answer was 14 to 46 percent too small. The metric also cannot say if the scale, the tracking or a guess was the problem.

</details>

**6. Why does the bootstrap draw videos and not questions?**
<details><summary>Model answer</summary>

Because questions about one video share its problems, such as a hard scale. They are not independent. If I draw single questions, I pretend to have 158 independent facts, but I have 24 videos. In a made-up test, intervals over questions contained the truth only 76 percent of the time instead of 95.

</details>

**7. Did that change your conclusions?**
<details><summary>Model answer</summary>

No. The context intervals became wider, for example minus 0.031 to plus 0.077 for the average. The distillation interval moved only a little and stays above zero. The pixel interval became narrower, which can happen. I report both versions, so everyone can see it.

</details>

**8. With only 6 videos per type, can you trust the bootstrap?**
<details><summary>Model answer</summary>

Not fully. With few groups it is a bit too narrow: 91 percent instead of 95 in my made-up test. So I added a stricter interval with a Student t factor, which reached 95 percent in the same test. The conclusions are the same with it. More videos would be the real solution.

</details>

**9. Why paired comparisons?**
<details><summary>Model answer</summary>

Both settings answer the same questions. Some are hard for both. If I compare two separate averages, that shared difficulty adds noise. If I take the difference per question first, it cancels, and I can see smaller effects.

</details>

**10. Tell me about the contamination.**
<details><summary>Model answer</summary>

A published model scored 0.737 on my validation set, and the base only 0.425. I compared the video names and found all 24 validation videos in its training pool. I then removed those videos and their variants from my own training set. But my labels still came from that model. So knowledge about the validation videos may pass on indirectly. I cannot say how much.

</details>

**11. How did you test the distilled model cleanly?**
<details><summary>Model answer</summary>

On videos that neither the teacher nor the student has seen. I built a renderer that makes scenes with exact answers. I fixed the rule before the run: if the gain there is less than a third of 0.092, I treat most of it as leakage. The result was plus 0.065, with an interval from 0.041 to 0.090, so the rule says it is not mostly leakage. The limit of this test: simulated scenes are simpler than real videos.

</details>

**12. What is LoRA, and why did you use it?**
<details><summary>Model answer</summary>

LoRA keeps the big model frozen and trains small extra matrices next to its layers. I trained about 32 million numbers instead of billions. That saves memory, and only the small part has to be stored. It took 2.5 hours for 2,991 examples on one GPU.

</details>

**13. Why did more frames not help?**
<details><summary>Model answer</summary>

I do not know, and I am careful here. For a smooth motion, a few frames can contain enough information; my geometry demo shows that three can be enough. Or the model does not use the extra frames. To separate the two, I would shuffle the frames. I ran this test: 0.448 shuffled, 0.443 in order. So I see no sign that the model uses the order. But with 24 videos the interval is wide, and I cannot rule out a small effect.

</details>

**14. What would you try next?**
<details><summary>Model answer</summary>

I already tried three ideas from my first list. The test on new simulated scenes worked. Correcting the scale did not help. Training only on my own simulated scenes gave no proven gain on the benchmark. Next I would make the scenes more varied: textures, lighting, cameras, real backgrounds. I would also train on pairs where only the given scale differs. And I would build a pipeline that measures explicitly: detect the objects, track them, apply the known scale. There the code does the arithmetic and the model only has to find the objects.

</details>

**15. Why did accepting answers without a unit change the score so much?**
<details><summary>Model answer</summary>

The model often wrote only the number. The strict parser rejected 65 of 158 answers. The question already names the unit, so reading a plain number in that unit is reasonable. The score went from 0.271 to 0.425. The model did not get better, my measurement did. I report which mode I used, and a wrong unit is still rejected.

</details>

**16. Tell me about a bug you found.**
<details><summary>Model answer</summary>

The acceleration function took the speed of the first and of the last step and divided by the time of the whole track. But each speed belongs to the middle of its step, so the time between them is shorter. With three frames the answer was half of the truth. It showed up when the function was tested on a motion with known acceleration. Now a test with three different time patterns covers it.

</details>

**17. How is the project tested?**
<details><summary>Model answer</summary>

With known answers: scenes with exact sizes and speeds, a metric on simple numbers, a constant acceleration. Copies of a question must not make an interval over videos narrower. Other tests check that the tables in the README match the saved files. CI runs lint, tests and the demo on Python 3.10 and 3.12, without any model.

</details>

**18. How do you know that the model really looks at the video?**
<details><summary>Model answer</summary>

For the base model, I often do not. In 21% of its answers it repeats the number from the question, although that number is right in only 4% of the cases. That is a shortcut. After distillation it copies a bit less, and its answers follow the true speeds much better: rank correlation 0.85 instead of 0.55. I found this after looking at the answers, so I fixed a rule and tested it on new scenes. I kept the video and made every length 1.7 times larger, so the right answer also grows 1.7 times. The base model landed on the changed number in 15% of the scenes, the distilled one in 10%. But the distilled answer did not change at all in 55% of the scenes, against 37% for the base model. So a better score did not mean better measuring. Next I would train on pairs like this, where only the given scale tells the two answers apart.

</details>

**19. You ask the model five times. Why the median, and is it worth it?**
<details><summary>Model answer</summary>

One wrong unit or one wild guess can pull an average far away. The median ignores it. The score rises from 0.445 to 0.480. But it costs five times the computing, and with 24 videos the evidence is just enough. Also, one random answer alone was already a bit better than the normal answer, so part of the gain may not come from the median. I would use it when a wrong measurement is expensive, and I would test three answers first, because five were not clearly better than three.

</details>

**20. Your model gained 0.29 on simulated scenes. Why don't you call it a success?**
<details><summary>Model answer</summary>

Because the rule was about the benchmark, and there the gain is 0.05 with an interval from −0.02 to +0.12. That contains zero. The simulated test scenes come from the same renderer as the training scenes, so the model has a home advantage. It learned my small world: simple shapes and a few kinds of motion. That does not carry over clearly. This is the sim-to-real gap. It is also not proof that the training is useless, because 24 videos can only show large effects. The next step is more varied scenes and more test videos.

</details>

## 7. Interview kit

```mermaid
flowchart LR
    A["Question<br/>can a small model<br/>measure physics?"] --> B["Test<br/>12 settings,<br/>158 questions"]
    B --> C["Result<br/>about 0.44,<br/>no clear lever"]
    C --> D["Surprise<br/>+0.092 from<br/>distillation"]
    D --> E["Audit<br/>teacher trained on<br/>the test videos"]
    E --> F["Clean test<br/>+0.065 on 600<br/>new scenes"]
```

**60-second pitch** (practise it, then use your own words)

> Vision-language models can describe a video, but can a small one measure it? I tested a four-billion-parameter model on 158 public questions about size, speed and
> acceleration. I changed the number of frames, the resolution and the context, and I compared all settings on the same questions. Nothing gave a clear gain, and the
> score stayed around 0.44 out of 1. Then I trained an adapter on the answers of a stronger public model, and the score rose by 0.09. That looked great, so I checked the
> data. The stronger model had trained on all 24 validation videos. I had removed those videos from my own training, but the labels still came from that model. So I did
> not claim the gain. Instead I simulated 600 new scenes with exact answers, and I fixed a rule before the test: below 0.031, I would call it leakage. The gain was 0.065.
> So the model really learned something, but less clearly than the first number suggested. I also found that my first intervals treated questions about the same video as
> independent, and I corrected that.

**CV bullet points** (use only what you can explain)

- Evaluated a 4B vision-language model on 158 video questions about size, speed and acceleration in 12 settings of frames, resolution and context, with paired 95% intervals over whole videos.
- Fine-tuned the model with LoRA on 2,991 teacher answers (+0.092 on the validation score), found in an audit that the teacher had trained on all 24 validation videos, and confirmed a gain of +0.065 [+0.041, +0.090] on 600 new simulated scenes.
- Replaced question-level intervals by video-level ones and showed in a simulation that they contain the truth 91% of the time instead of 76% (goal 95%).
- Built a tested Python package with a one-command CPU demo that measures made-up scenes with known answers, and CI on two Python versions.

**Be ready for these follow-ups**
- *"So the project failed?"* No. Most ideas gave no clear gain, and I can show which. The largest gain survived a test that could have disproved it.
- *"What was your part?"* Say openly that you worked with an AI assistant and used a public recipe and public teacher answers. Then explain one decision and its reason.
- *"Is +0.092 real?"* The size is not, the direction is. The teacher knew those videos. On 600 new simulated scenes the gain is +0.065. On new real videos it is not tested.

## 8. Functions to explain line by line

| Function | File in `src/physics_through_ai_eyes/` | Say this |
|---|---|---|
| `row_mra`, `score_rows` | `mra.py` | Error in percent, count the limits, average per type, then over types |
| `bootstrap_interval` | `intervals.py` | Sum per video, draw videos inside each type, take the middle 95% |
| `few_groups_interval` | `intervals.py` | Standard error between videos times a Student t factor |
| `speed_from_track`, `acceleration_from_track` | `tracking.py` | Pixels times scale divided by time; two speeds and the time between them |
| `parse_answer` | `answer_contract.py` | One number, right unit, nothing else |
| `video_family`, `build_rows` | `distill_set.py` | Join by id, drop every variant of a validation video, stop if one is left |
| `study` | `scripts/clean_summary.py` (other folder) | The clean model against base and distilled, on the same questions |
| `_encode_target_row` | `training.py` | Bonus question: only the answer tokens get a label, all others are -100 |
