# Implementation status

Validates an example model answer. It does not include video inference, model weights, fine-tuning, or a reproduction of the winning score.

## Reference

https://github.com/SuperCuteCC/ComTrackB

## Project layout

- `src/physics_through_ai_eyes/stages.py`: individual processing steps.
- `src/physics_through_ai_eyes/pipeline_registry.py`: pipeline ordering.
- `conf/base/parameters.yml`: example configuration.

## Setup

Install with `pip install -e .`, then use `kedro run` from the repository root. This project has not yet been executed or benchmarked.
