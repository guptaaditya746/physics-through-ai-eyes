# Simulation transfer — working manuscript

## Abstract

Quantitative video questions require relating image motion to physical scale. The simulation improvement in this repo leaves transfer to real videos uncertain. We propose a paired study of camera-randomised adapter against original simulator adapter. The primary question is whether the change improves mean relative accuracy on unseen groups.

## Methods

Match trajectories and training budgets. Reserve separately captured videos and report each quantity independently. The proposed search varies camera variation probability over 0.25, 0.5, 1. We select the best mean development gain, resolving ties by the listed order. Each video family contributes equally to the exploratory estimate.

Compute the existing MRA scorer per video and average within family. Retain invalid answers in the denominator.

## Planned results

| Comparison | Independent groups | Reference | Candidate | Signed gain | Interval |
| --- | --- | --- | --- | --- | --- |
| mean relative accuracy | pending | pending | pending | pending | pending |

Figure 1 will show the held-out paired gain with a zero reference line. Report the study-specific checks alongside the [replay report](REMOTE.md). Keep synthetic controls separate from measured evidence.

## Limitations

Questions about one clip share visual evidence. Resample complete video families. The development search adds selection uncertainty. The group bootstrap conditions on the already selected setting. Report how many groups were available and whether confirmation used genuinely fresh data.

## Reference

[QuantiPhy](https://arxiv.org/abs/2512.19526)
