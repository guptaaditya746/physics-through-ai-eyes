# Row inspection: sweep_q_f48_p262144

158 rows; bare numbers accepted. Our scorer, not the official evaluator.

| outcome | rows |
| --- | --- |
| rejected | 1 |
| scored | 151 |
| zero | 6 |

## Why rows were lost

| reason | rows |
| --- | --- |
| model answered 0 | 6 |
| Answer has too many significant digits | 1 |

## Bias of scored rows (median log10 prediction/truth; 0 = unbiased, +0.3 = 2x too big)

| category | n | median log10 ratio | over | under |
| --- | --- | --- | --- | --- |
| S2 | 32 | -0.15 | 9 | 23 |
| D2 | 36 | +0.03 | 20 | 16 |
| S3 | 36 | -0.15 | 9 | 26 |
| D3 | 47 | -0.02 | 20 | 26 |

## Invalid rows

| id | cat | video | outcome | raw answer | reason | question |
| --- | --- | --- | --- | --- | --- | --- |
| 508 | D2 | simulation_0193 | rejected | `1089342.0` | Answer has too many significant digits | What is the orbital diameter of the Ganymede model? |
| 1130 | S3 | simulation_0015 | zero | `0` | model answered 0 | What is the average speed of the bird in m/s? |
| 1990 | S3 | simulation_0170_segmented | zero | `0` | model answered 0 | What is the acceleration of the astronaut at time 0.5s in m/s^2? |
| 1992 | S3 | simulation_0170_segmented | zero | `0` | model answered 0 | What is the acceleration of the astronaut at time 1s in m/s^2? |
| 1994 | S3 | simulation_0170_segmented | zero | `0` | model answered 0 | What is the acceleration of the astronaut at time 2s in m/s^2? |
| 1996 | S3 | simulation_0170_segmented | zero | `0` | model answered 0 | What is the acceleration of the astronaut at time 3s in m/s^2? |
| 1828 | S3 | simulation_0034_segmented | zero | `0` | model answered 0 | What is the average speed of the boat in m/s? |

## Most-wrong scored rows

| id | cat | prediction | truth | unit | MRA | question |
| --- | --- | --- | --- | --- | --- | --- |
| 509 | D2 | 1.8e+08 | 8.53 | m | 0.0 | What is the orbital diameter of the Callisto model? |
| 499 | D2 | 142960 | 1.76 | m | 0.0 | What is the diameter of the model of Jupiter (the one at the center) … |
| 505 | D2 | 5262 | 0.137 | m | 0.0 | What is the diameter of the model of Ganymede in meters? |
| 506 | D2 | 100000 | 3.31 | m | 0.0 | What is the orbital diameter of the Io model? |
| 2522 | S3 | 1.5 | 49.69 | cm | 0.0 | What is the displacement of the ping pong ball between 1.0s and 1.4s … |
| 503 | D2 | 3.6 | 0.137 | m | 0.0 | What is the diameter of the model of Io in meters? |
| 1896 | D2 | 0.2 | 5 | m/s | 0.0 | What is the average speed of the boat in m/s? |
| 504 | D2 | 3.12 | 0.137 | m | 0.0 | What is the diameter of the model of Europa in meters? |
| 515 | D2 | 0.04 | 0.00188 | m | 0.0 | What is the horizontal width of the “skynova” text on the bottle in m… |
| 403 | S2 | 0.5 | 10 | m | 0.0 | What is the height of the ball return opening in meters? |
