# Row inspection: base_bare_fp16

158 rows; bare numbers accepted. Our scorer, not the official evaluator.

| outcome | rows |
| --- | --- |
| scored | 152 |
| zero | 6 |

## Why rows were lost

| reason | rows |
| --- | --- |
| model answered 0 | 6 |

## Bias of scored rows (median log10 prediction/truth; 0 = unbiased, +0.3 = 2x too big)

| category | n | median log10 ratio | over | under |
| --- | --- | --- | --- | --- |
| S2 | 32 | -0.12 | 9 | 23 |
| D2 | 37 | +0.06 | 22 | 15 |
| S3 | 36 | -0.18 | 9 | 26 |
| D3 | 47 | -0.03 | 19 | 27 |

## Invalid rows

| id | cat | video | outcome | raw answer | reason | question |
| --- | --- | --- | --- | --- | --- | --- |
| 1130 | S3 | simulation_0015 | zero | `0` | model answered 0 | What is the average speed of the bird in m/s? |
| 1990 | S3 | simulation_0170_segmented | zero | `0` | model answered 0 | What is the acceleration of the astronaut at time 0.5s in m/s^2? |
| 1992 | S3 | simulation_0170_segmented | zero | `0` | model answered 0 | What is the acceleration of the astronaut at time 1s in m/s^2? |
| 1994 | S3 | simulation_0170_segmented | zero | `0` | model answered 0 | What is the acceleration of the astronaut at time 2s in m/s^2? |
| 1996 | S3 | simulation_0170_segmented | zero | `0` | model answered 0 | What is the acceleration of the astronaut at time 3s in m/s^2? |
| 1828 | S3 | simulation_0034_segmented | zero | `0` | model answered 0 | What is the average speed of the boat in m/s? |

## Most-wrong scored rows

| id | cat | prediction | truth | unit | MRA | question |
| --- | --- | --- | --- | --- | --- | --- |
| 507 | D2 | 2.3e+11 | 4.24 | m | 0.0 | What is the orbital diameter of the Europa model? |
| 509 | D2 | 1.88e+11 | 8.53 | m | 0.0 | What is the orbital diameter of the Callisto model? |
| 508 | D2 | 1.08e+06 | 5.55 | m | 0.0 | What is the orbital diameter of the Ganymede model? |
| 506 | D2 | 421720 | 3.31 | m | 0.0 | What is the orbital diameter of the Io model? |
| 499 | D2 | 142961 | 1.76 | m | 0.0 | What is the diameter of the model of Jupiter (the one at the center) … |
| 505 | D2 | 5262 | 0.137 | m | 0.0 | What is the diameter of the model of Ganymede in meters? |
| 503 | D2 | 1e-05 | 0.137 | m | 0.0 | What is the diameter of the model of Io in meters? |
| 502 | D2 | 10779.5 | 0.808 | m/s | 0.0 | What is the average orbital speed of the model of Ganymede in m/s? |
| 2522 | S3 | 1.5 | 49.69 | cm | 0.0 | What is the displacement of the ping pong ball between 1.0s and 1.4s … |
| 504 | D2 | 3.12 | 0.137 | m | 0.0 | What is the diameter of the model of Europa in meters? |
