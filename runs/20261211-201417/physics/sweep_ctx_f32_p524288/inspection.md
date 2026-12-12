# Row inspection: sweep_ctx_f32_p524288

158 rows; bare numbers accepted. Our scorer, not the official evaluator.

| outcome | rows |
| --- | --- |
| scored | 154 |
| zero | 4 |

## Why rows were lost

| reason | rows |
| --- | --- |
| model answered 0 | 4 |

## Bias of scored rows (median log10 prediction/truth; 0 = unbiased, +0.3 = 2x too big)

| category | n | median log10 ratio | over | under |
| --- | --- | --- | --- | --- |
| S2 | 32 | -0.07 | 14 | 18 |
| D2 | 37 | -0.07 | 13 | 24 |
| S3 | 38 | -0.14 | 11 | 27 |
| D3 | 47 | -0.01 | 21 | 25 |

## Invalid rows

| id | cat | video | outcome | raw answer | reason | question |
| --- | --- | --- | --- | --- | --- | --- |
| 1990 | S3 | simulation_0170_segmented | zero | `0` | model answered 0 | What is the acceleration of the astronaut at time 0.5s in m/s^2? |
| 1992 | S3 | simulation_0170_segmented | zero | `0` | model answered 0 | What is the acceleration of the astronaut at time 1s in m/s^2? |
| 1994 | S3 | simulation_0170_segmented | zero | `0` | model answered 0 | What is the acceleration of the astronaut at time 2s in m/s^2? |
| 1996 | S3 | simulation_0170_segmented | zero | `0` | model answered 0 | What is the acceleration of the astronaut at time 3s in m/s^2? |

## Most-wrong scored rows

| id | cat | prediction | truth | unit | MRA | question |
| --- | --- | --- | --- | --- | --- | --- |
| 503 | D2 | 0.001 | 0.137 | m | 0.0 | What is the diameter of the model of Io in meters? |
| 1991 | S3 | 0.1 | 5.938 | m/s | 0.0 | What is the speed of the astronaut at time 1s in m/s? |
| 403 | S2 | 0.21 | 10 | m | 0.0 | What is the height of the ball return opening in meters? |
| 3051 | D3 | 0.04 | 1.6913 | m | 0.0 | What is the distance between the soccer ball and the floor at 2.0s in… |
| 498 | D2 | 0.004 | 0.137 | m | 0.0 | What is the diameter of the model of Callisto in meters? |
| 504 | D2 | 0.004 | 0.137 | m | 0.0 | What is the diameter of the model of Europa in meters? |
| 2349 | D3 | 33.4 | 857.9 | cm | 0.0 | What is the width of the desk in cm? |
| 2604 | S3 | 12.5 | 201.73 | cm/s | 0.0 | What is the velocity of the red ball at 0.2s in cm/s? |
| 1129 | S3 | 10.5 | 0.72 | m | 0.0 | What is the vertical depth (thickness) of the open roof frame (top ed… |
| 499 | D2 | 0.14 | 1.76 | m | 0.0 | What is the diameter of the model of Jupiter (the one at the center) … |
