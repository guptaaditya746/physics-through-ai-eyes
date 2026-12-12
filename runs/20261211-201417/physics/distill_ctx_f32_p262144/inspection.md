# Row inspection: distill_ctx_f32_p262144

158 rows; bare numbers accepted. Our scorer, not the official evaluator.

| outcome | rows |
| --- | --- |
| scored | 158 |

## Why rows were lost

| reason | rows |
| --- | --- |
| (none) | 0 |

## Bias of scored rows (median log10 prediction/truth; 0 = unbiased, +0.3 = 2x too big)

| category | n | median log10 ratio | over | under |
| --- | --- | --- | --- | --- |
| S2 | 32 | -0.08 | 12 | 20 |
| D2 | 37 | -0.04 | 12 | 25 |
| S3 | 42 | -0.07 | 12 | 28 |
| D3 | 47 | -0.01 | 19 | 26 |

## Invalid rows

| id | cat | video | outcome | raw answer | reason | question |
| --- | --- | --- | --- | --- | --- | --- |

## Most-wrong scored rows

| id | cat | prediction | truth | unit | MRA | question |
| --- | --- | --- | --- | --- | --- | --- |
| 1996 | S3 | 0.012 | 6.885 | m/s^2 | 0.0 | What is the acceleration of the astronaut at time 3s in m/s^2? |
| 1990 | S3 | 0.012 | 6.227 | m/s^2 | 0.0 | What is the acceleration of the astronaut at time 0.5s in m/s^2? |
| 1992 | S3 | 0.012 | 3.604 | m/s^2 | 0.0 | What is the acceleration of the astronaut at time 1s in m/s^2? |
| 1994 | S3 | 0.012 | 1.641 | m/s^2 | 0.0 | What is the acceleration of the astronaut at time 2s in m/s^2? |
| 403 | S2 | 0.21 | 10 | m | 0.0 | What is the height of the ball return opening in meters? |
| 503 | D2 | 0.006 | 0.137 | m | 0.0 | What is the diameter of the model of Io in meters? |
| 504 | D2 | 0.008 | 0.137 | m | 0.0 | What is the diameter of the model of Europa in meters? |
| 2349 | D3 | 50.8 | 857.9 | cm | 0.0 | What is the width of the desk in cm? |
| 2606 | S3 | 104.88 | 1086.09 | cm/s^2 | 0.0 | What is the acceleration of the red ball at 0.2s in cm/s^2? |
| 507 | D2 | 0.42 | 4.24 | m | 0.0 | What is the orbital diameter of the Europa model? |
