# Row inspection: sweep_ctx_f16_p524288

158 rows; bare numbers accepted. Our scorer, not the official evaluator.

| outcome | rows |
| --- | --- |
| scored | 155 |
| zero | 3 |

## Why rows were lost

| reason | rows |
| --- | --- |
| model answered 0 | 3 |

## Bias of scored rows (median log10 prediction/truth; 0 = unbiased, +0.3 = 2x too big)

| category | n | median log10 ratio | over | under |
| --- | --- | --- | --- | --- |
| S2 | 32 | -0.07 | 14 | 18 |
| D2 | 37 | -0.07 | 14 | 23 |
| S3 | 39 | -0.22 | 12 | 26 |
| D3 | 47 | -0.04 | 18 | 28 |

## Invalid rows

| id | cat | video | outcome | raw answer | reason | question |
| --- | --- | --- | --- | --- | --- | --- |
| 1130 | S3 | simulation_0015 | zero | `0` | model answered 0 | What is the average speed of the bird in m/s? |
| 1994 | S3 | simulation_0170_segmented | zero | `0` | model answered 0 | What is the acceleration of the astronaut at time 2s in m/s^2? |
| 1996 | S3 | simulation_0170_segmented | zero | `0` | model answered 0 | What is the acceleration of the astronaut at time 3s in m/s^2? |

## Most-wrong scored rows

| id | cat | prediction | truth | unit | MRA | question |
| --- | --- | --- | --- | --- | --- | --- |
| 498 | D2 | 0.001 | 0.137 | m | 0.0 | What is the diameter of the model of Callisto in meters? |
| 503 | D2 | 0.001 | 0.137 | m | 0.0 | What is the diameter of the model of Io in meters? |
| 1831 | S3 | 0.01 | 1.3 | m/s | 0.0 | What is the average speed of the person in m/s? |
| 403 | S2 | 0.21 | 10 | m | 0.0 | What is the height of the ball return opening in meters? |
| 504 | D2 | 0.004 | 0.137 | m | 0.0 | What is the diameter of the model of Europa in meters? |
| 2349 | D3 | 33.5 | 857.9 | cm | 0.0 | What is the width of the desk in cm? |
| 505 | D2 | 0.006 | 0.137 | m | 0.0 | What is the diameter of the model of Ganymede in meters? |
| 515 | D2 | 0.042 | 0.00188 | m | 0.0 | What is the horizontal width of the “skynova” text on the bottle in m… |
| 2164 | S2 | 26.8 | 1.2 | cm/s | 0.0 | What is the average velocity of the saw cutting the block in cm/s? |
| 2604 | S3 | -12.5 | 201.73 | cm/s | 0.0 | What is the velocity of the red ball at 0.2s in cm/s? |
