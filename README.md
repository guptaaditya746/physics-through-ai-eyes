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

Attribution and licenses are in [NOTICE.md](NOTICE.md). Nothing here has been run, so no score is claimed. See [implementation details](docs/implementation.md) for setup and limits.
