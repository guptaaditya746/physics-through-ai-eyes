# Row inspection: comtrackb_adapter_strict

158 rows; bare numbers rejected. Our scorer, not the official evaluator.

| outcome | rows |
| --- | --- |
| rejected | 11 |
| scored | 147 |

## Why rows were lost

| reason | rows |
| --- | --- |
| Answer has too many significant digits | 11 |

## Bias of scored rows (median log10 prediction/truth; 0 = unbiased, +0.3 = 2x too big)

| category | n | median log10 ratio | over | under |
| --- | --- | --- | --- | --- |
| S2 | 31 | +0.01 | 17 | 13 |
| D2 | 37 | +0.00 | 14 | 17 |
| S3 | 37 | +0.00 | 18 | 18 |
| D3 | 42 | +0.00 | 14 | 20 |

## Invalid rows

| id | cat | video | outcome | raw answer | reason | question |
| --- | --- | --- | --- | --- | --- | --- |
| 2272 | S2 | internet_0027 | rejected | `15.1509611277661520 cm` | Answer has too many significant digits | What is the initial distance between the black ball and the purple ba… |
| 2520 | S3 | captured_0021x | rejected | `75.98389030328553 cm/s` | Answer has too many significant digits | What is the velocity of the ping pong ball at 1.2s in cm/s? |
| 2523 | S3 | captured_0021x | rejected | `58.36032 cm` | Answer has too many significant digits | What is the width of the table in cm? |
| 2345 | D3 | captured_0013 | rejected | `14.629600000000002 cm` | Answer has too many significant digits | What is the height of the cup in cm? |
| 2350 | D3 | captured_0013 | rejected | `29.5696408950983616 cm` | Answer has too many significant digits | What is the length of the slope in cm? |
| 2717 | S3 | captured_0034as | rejected | `19.0290134519045372 cm` | Answer has too many significant digits | What is the length of the pencil bag in cm? |
| 2718 | S3 | captured_0034as | rejected | `17.3792175206973184 cm` | Answer has too many significant digits | What is the diameter of the soccer ball in cm? |
| 2720 | S3 | captured_0034as | rejected | `97.78236572183335 cm/s` | Answer has too many significant digits | What is the velocity of the right tennis ball at 1.3s in cm/s? |
| 2915 | D3 | captured_0041x | rejected | `17.771654621297988 cm` | Answer has too many significant digits | What is the soccer ball's diameter in cm? |
| 3048 | D3 | captured_0061 | rejected | `17.3290270489555846 cm` | Answer has too many significant digits | What is the diameter of the soccer ball in cm? |
| 3050 | D3 | captured_0061 | rejected | `1.371899142699889 m` | Answer has too many significant digits | What is the distance between the basketball and the yoga ball at 2.0s… |

## Most-wrong scored rows

| id | cat | prediction | truth | unit | MRA | question |
| --- | --- | --- | --- | --- | --- | --- |
| 2349 | D3 | 57.216 | 857.9 | cm | 0.0 | What is the width of the desk in cm? |
| 403 | S2 | 0.775 | 10 | m | 0.0 | What is the height of the ball return opening in meters? |
| 513 | D2 | 0.0278 | 0.00307 | m | 0.0 | What is the diameter of the plunge tube in meters? |
| 2917 | D3 | 0.98 | 0.198 | m | 0.0 | What is the distance from the soccer ball to the person at 1.5s in me… |
| 1130 | S3 | 5.93 | 1.3 | m/s | 0.0 | What is the average speed of the bird in m/s? |
| 401 | S2 | 1.16 | 0.339 | m/s^2 | 0.0 | What is the acceleration of the ball at time 1s in m/s^2? |
| 1548 | D3 | 28.5 | 9.8 | m/s | 0.0 | What is the speed of the car at 2s, in m/s? |
| 514 | D2 | 0.00375 | 0.00175 | m | 0.0 | What is the width of the droplet in meters? |
| 502 | D2 | 1.57 | 0.808 | m/s | 0.0 | What is the average orbital speed of the model of Ganymede in m/s? |
| 516 | D2 | 0.027 | 0.014 | m | 0.0 | What is the vertical height of the “skynova” lettering on the bottle … |
