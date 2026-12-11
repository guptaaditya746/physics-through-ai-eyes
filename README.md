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

## What has been measured so far

The **inference path only** has been run, on the public 158-row validation set (`PaulineLi/QuantiPhy-validation`), using the base model with **no adapter**, our own prompt, and our own readable MRA code (not the official evaluator):

| Where it ran | Precision | Average MRA | S2 | D2 | S3 | D3 |
| --- | --- | --- | --- | --- | --- | --- |
| Kaggle free T4 | fp16 | 0.424 | 0.397 | 0.370 | 0.360 | 0.570 |
| A100 (20 GB slice) | bf16 | 0.422 | 0.394 | 0.373 | 0.336 | 0.587 |

How to read this:

- It is a **baseline for this repository**, not a leaderboard result and not a reproduction of anyone's score. ComTrackB's reported 0.866 uses a trained adapter and other data; nothing here matches it.
- Two machines giving nearly the same number shows the pipeline works end to end. Small differences are expected from fp16 versus bf16.
- The scores use units that the question states: a bare number from the model is read in that unit (`--accept-bare-number`). In an earlier strict-unit run 41.8% of answers were rejected for a missing unit and the average was 0.265.
- Training (LoRA) has **not** been run, and no adapter has been tested.

To repeat the measurement: [`kaggle/run_validation.py`](kaggle/run_validation.py) for a Kaggle notebook, or [`cluster/run_validation.sh`](cluster/run_validation.sh) for a Slurm or plain GPU shell.

Attribution and licenses are in [NOTICE.md](NOTICE.md). See [implementation details](docs/implementation.md) for setup and limits.

> **Caveat on adapters:** all 24 validation videos also occur in ComTrackB's training pool, so any score measured with their adapter on this validation set is not a clean generalisation estimate. See [docs/overlap-audit.md](docs/overlap-audit.md).
