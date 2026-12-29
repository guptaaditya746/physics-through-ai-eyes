# Simulation transfer

**Does varying camera geometry improve real-video measurement?**

Proposed follow-up. Execution is pending. [Existing project](../README.md) · [Ideas and prior decisions](../docs/ideas-log.md) · [Learning notes](../NOTES.md)

## Reading and reproduction

Quantitative video questions require relating image motion to physical scale. The simulation improvement in this repo leaves transfer to real videos uncertain. [Read the reference](https://arxiv.org/abs/2512.19526)

Start with [the existing project entry point](../cluster/run_all.sh). Match its split, preprocessing, scorer and compute budget before changing one factor. Record the upstream revision, dataset version, reported value, reproduced value and difference. If the population or metric differs, report the two estimates separately.

## Comparison

| Choice | Proposed design |
| --- | --- |
| Reference | original simulator adapter |
| Candidate | camera-randomised adapter |
| Outcome | mean relative accuracy (higher is better) |
| Independent unit | video family |
| Development grid | camera variation probability · 0.25, 0.5, 1 |

Match trajectories and training budgets. Reserve separately captured videos and report each quantity independently.

**Source fields.** video, family, quantity, unit, ground truth, model answer and scorer version. Keep raw data in its authorised environment. Export only paired aggregate scores. Check missingness, duplicate IDs, group sizes, outliers, failed runs and split overlap before fitting. Keep the same cases across settings.

## Interview questions

**How is the endpoint calculated?** Compute the existing MRA scorer per video and average within family. Retain invalid answers in the denominator.

**What could produce a misleading win?** Questions about one clip share visual evidence. Resample complete video families.

**Why compare in pairs?** For matched scores A and B, Var(B − A) = Var(A) + Var(B) − 2 Cov(A,B). Shared difficulty can reduce the variance of the difference. Equal group weights answer a different question from pooling all cases.

## Next decision

Check the original study criteria first. Freeze the setting on development scores. Inspect the held-out effect, its interval and the failure cases before accepting a change. Treat this replay as exploratory wherever the project specifies a different scorer, weighting or multiple-testing rule.

[Remote workflow](REMOTE.md) · [Machine-readable grid](study.json) · [Paper draft](manuscript.md)
