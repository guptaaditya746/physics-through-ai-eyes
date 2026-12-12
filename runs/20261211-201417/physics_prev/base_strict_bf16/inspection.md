# Row inspection: base_strict_bf16

158 rows; bare numbers rejected. Our scorer, not the official evaluator.

| outcome | rows |
| --- | --- |
| rejected | 65 |
| scored | 93 |

## Why rows were lost

| reason | rows |
| --- | --- |
| Unit is missing or unsupported | 63 |
| answer parses; refused for token limit or missing EOS | 1 |
| Answer has too many significant digits | 1 |

## Bias of scored rows (median log10 prediction/truth; 0 = unbiased, +0.3 = 2x too big)

| category | n | median log10 ratio | over | under |
| --- | --- | --- | --- | --- |
| S2 | 14 | -0.14 | 3 | 11 |
| D2 | 24 | +0.03 | 13 | 11 |
| S3 | 21 | -0.02 | 9 | 12 |
| D3 | 34 | -0.03 | 14 | 19 |

## Invalid rows

| id | cat | video | outcome | raw answer | reason | question |
| --- | --- | --- | --- | --- | --- | --- |
| 2273 | S2 | internet_0027 | rejected | `22.5` | Unit is missing or unsupported | What is the white ball's average velocity in 1.00s to 2.00s in cm/s? |
| 2275 | S2 | internet_0027 | rejected | `12.5` | Unit is missing or unsupported | What is the final distance between the purple ball and the black ball… |
| 2276 | S2 | internet_0027 | rejected | `-1.5` | Unit is missing or unsupported | What is the acceleration of the yellow ball on the left at 2.00s in c… |
| 2228 | D2 | internet_0019 | rejected | `22` | Unit is missing or unsupported | What is the size of the ball in cm? |
| 2230 | D2 | internet_0019 | rejected | `175` | Unit is missing or unsupported | What is the height of the person on the left (the passer) in cm? |
| 2231 | D2 | internet_0019 | rejected | `175` | Unit is missing or unsupported | What is the height of the person on the right (the receiver) in cm? |
| 2233 | D2 | internet_0019 | rejected | `-0.5` | Unit is missing or unsupported | What is the velocity of the ball at 1.00s in m/s? |
| 2234 | D2 | internet_0019 | rejected | `-0.5` | Unit is missing or unsupported | What is the (average) horizontal velocity of the ball in m/s? |
| 2153 | S2 | internet_0001 | rejected | `22.2` | Unit is missing or unsupported | What is the average speed of the black car in m/s? |
| 142 | S2 | simulation_0089 | rejected | `1.5` | Unit is missing or unsupported | What is the average speed of the small bird in m/s? |
| 143 | S2 | simulation_0089 | rejected | `2.5` | Unit is missing or unsupported | What is the average speed of the big bird in m/s? |
| 144 | S2 | simulation_0089 | rejected | `-10.5 m` | answer parses; refused for token limit or missing EOS | What is the horizontal distance(XY-plane) between the big bird and th… |
| 398 | S2 | simulation_0163 | rejected | `2.4` | Unit is missing or unsupported | What is the speed of the ball at time 0.5s in m/s? |
| 399 | S2 | simulation_0163 | rejected | `-1.2` | Unit is missing or unsupported | What is the acceleration of the ball at time 0.5s in m/s^2? |
| 400 | S2 | simulation_0163 | rejected | `2.5` | Unit is missing or unsupported | What is the speed of the ball at time 1s in m/s? |
| 401 | S2 | simulation_0163 | rejected | `-1.5` | Unit is missing or unsupported | What is the acceleration of the ball at time 1s in m/s^2? |
| 427 | S2 | simulation_0171 | rejected | `0.8` | Unit is missing or unsupported | What is the speed of the astronaut at time 0.5s in m/s? |
| 428 | S2 | simulation_0171 | rejected | `-1.62` | Unit is missing or unsupported | What is the acceleration of the astronaut at time 0.5s in m/s^2? |
| 430 | S2 | simulation_0171 | rejected | `-1.62` | Unit is missing or unsupported | What is the acceleration of the astronaut at time 1s in m/s^2? |
| 431 | S2 | simulation_0171 | rejected | `0.5` | Unit is missing or unsupported | What is the speed of the astronaut at time 2s in m/s? |
| 432 | S2 | simulation_0171 | rejected | `-1.62` | Unit is missing or unsupported | What is the acceleration of the astronaut at time 2s in m/s^2? |
| 433 | S2 | simulation_0171 | rejected | `0.25` | Unit is missing or unsupported | What is the speed of the astronaut at time 3s in m/s? |
| 434 | S2 | simulation_0171 | rejected | `-1.62` | Unit is missing or unsupported | What is the acceleration of the astronaut at time 3s in m/s^2? |
| 513 | D2 | simulation_0196 | rejected | `0.002` | Unit is missing or unsupported | What is the diameter of the plunge tube in meters? |
| 514 | D2 | simulation_0196 | rejected | `0.00015` | Unit is missing or unsupported | What is the width of the droplet in meters? |
| 515 | D2 | simulation_0196 | rejected | `0.025` | Unit is missing or unsupported | What is the horizontal width of the “skynova” text on the bottle in m… |
| 516 | D2 | simulation_0196 | rejected | `0.08` | Unit is missing or unsupported | What is the vertical height of the “skynova” lettering on the bottle … |
| 503 | D2 | simulation_0193 | rejected | `0.00001` | Unit is missing or unsupported | What is the diameter of the model of Io in meters? |
| 505 | D2 | simulation_0193 | rejected | `0.00012` | Unit is missing or unsupported | What is the diameter of the model of Ganymede in meters? |
| 506 | D2 | simulation_0193 | rejected | `1200000` | Unit is missing or unsupported | What is the orbital diameter of the Io model? |
| 1896 | D2 | simulation_0098_segmented | rejected | `0.01` | Unit is missing or unsupported | What is the average speed of the boat in m/s? |
| 1130 | S3 | simulation_0015 | rejected | `0` | Unit is missing or unsupported | What is the average speed of the bird in m/s? |
| 1343 | D3 | simulation_0060 | rejected | `5.14` | Unit is missing or unsupported | What is the average speed of the yellow car in m/s？ |
| 1348 | D3 | simulation_0060 | rejected | `0.6` | Unit is missing or unsupported | What is the diameter of the bicycle wheel in meters? |
| 1349 | D3 | simulation_0060 | rejected | `0.67` | Unit is missing or unsupported | What is the average speed of the walking pedestrian in m/s? |
| 1351 | D3 | simulation_0060 | rejected | `5.2` | Unit is missing or unsupported | What is the average speed of the bicycle in m/s? |
| 1989 | S3 | simulation_0170_segmented | rejected | `0.5` | Unit is missing or unsupported | What is the speed of the astronaut at time 0.5s in m/s? |
| 1990 | S3 | simulation_0170_segmented | rejected | `0` | Unit is missing or unsupported | What is the acceleration of the astronaut at time 0.5s in m/s^2? |
| 1991 | S3 | simulation_0170_segmented | rejected | `0.5` | Unit is missing or unsupported | What is the speed of the astronaut at time 1s in m/s? |
| 1992 | S3 | simulation_0170_segmented | rejected | `0` | Unit is missing or unsupported | What is the acceleration of the astronaut at time 1s in m/s^2? |
| 1993 | S3 | simulation_0170_segmented | rejected | `0.5` | Unit is missing or unsupported | What is the speed of the astronaut at time 2s in m/s? |
| 1994 | S3 | simulation_0170_segmented | rejected | `0` | Unit is missing or unsupported | What is the acceleration of the astronaut at time 2s in m/s^2? |
| 1995 | S3 | simulation_0170_segmented | rejected | `0.25` | Unit is missing or unsupported | What is the speed of the astronaut at time 3s in m/s? |
| 1996 | S3 | simulation_0170_segmented | rejected | `0` | Unit is missing or unsupported | What is the acceleration of the astronaut at time 3s in m/s^2? |
| 1828 | S3 | simulation_0034_segmented | rejected | `0` | Unit is missing or unsupported | What is the average speed of the boat in m/s? |
| 1831 | S3 | simulation_0034_segmented | rejected | `0.67` | Unit is missing or unsupported | What is the average speed of the person in m/s? |
| 1833 | S3 | simulation_0034_segmented | rejected | `1.5` | Unit is missing or unsupported | What is the average speed of the eagle in m/s? |
| 2521 | S3 | captured_0021x | rejected | `-18.75` | Unit is missing or unsupported | What is the velocity of the ping pong ball at 1.4s in cm/s? |
| 2522 | S3 | captured_0021x | rejected | `2.54` | Unit is missing or unsupported | What is the displacement of the ping pong ball between 1.0s and 1.4s … |
| 2350 | D3 | captured_0013 | rejected | `25.5` | Unit is missing or unsupported | What is the length of the slope in cm? |
| 2604 | S3 | captured_0027s | rejected | `-19.5` | Unit is missing or unsupported | What is the velocity of the red ball at 0.2s in cm/s? |
| 2606 | S3 | captured_0027s | rejected | `-980.04` | Unit is missing or unsupported | What is the acceleration of the red ball at 0.2s in cm/s^2? |
| 2714 | S3 | captured_0034as | rejected | `22.5` | Unit is missing or unsupported | What is the velocity of the left tennis ball at 1.2s in cm/s? |
| 2715 | S3 | captured_0034as | rejected | `-19.5` | Unit is missing or unsupported | What is the velocity of the right tennis ball at 1.2s in cm/s? |
| 2719 | S3 | captured_0034as | rejected | `-18.5` | Unit is missing or unsupported | What is the velocity of the left tennis ball at 1.3s in cm/s? |
| 2720 | S3 | captured_0034as | rejected | `-21.666667 cm/s` | Answer has too many significant digits | What is the velocity of the right tennis ball at 1.3s in cm/s? |
| 2721 | S3 | captured_0034as | rejected | `28.5` | Unit is missing or unsupported | What is the total distance traveled by the left tennis ball in cm? |
| 2916 | D3 | captured_0041x | rejected | `0.45` | Unit is missing or unsupported | What is the soccer ball's displacement between 1.5s and 1.6s in meter… |
| 3047 | D3 | captured_0061 | rejected | `65` | Unit is missing or unsupported | What is the diameter of the yoga ball in cm? |
| 3048 | D3 | captured_0061 | rejected | `21` | Unit is missing or unsupported | What is the diameter of the soccer ball in cm? |
| 3049 | D3 | captured_0061 | rejected | `1.54` | Unit is missing or unsupported | What is the distance between the soccer ball and the basketball at 2.… |
| 3051 | D3 | captured_0061 | rejected | `0.42` | Unit is missing or unsupported | What is the distance between the soccer ball and the floor at 2.0s in… |
| 3052 | D3 | captured_0061 | rejected | `2.54` | Unit is missing or unsupported | What is the velocity of the soccer ball at 0.6s in m/s? |
| 3053 | D3 | captured_0061 | rejected | `2.2` | Unit is missing or unsupported | What is the velocity of the soccer ball at 0.9s in m/s? |
| 3055 | D3 | captured_0061 | rejected | `2.44` | Unit is missing or unsupported | What is the velocity of the basketball at 1.6s in m/s? |

## Most-wrong scored rows

| id | cat | prediction | truth | unit | MRA | question |
| --- | --- | --- | --- | --- | --- | --- |
| 508 | D2 | 1e+09 | 5.55 | m | 0.0 | What is the orbital diameter of the Ganymede model? |
| 507 | D2 | 1.8e+08 | 4.24 | m | 0.0 | What is the orbital diameter of the Europa model? |
| 509 | D2 | 1.8e+08 | 8.53 | m | 0.0 | What is the orbital diameter of the Callisto model? |
| 499 | D2 | 142960 | 1.76 | m | 0.0 | What is the diameter of the model of Jupiter (the one at the center) … |
| 504 | D2 | 3.12 | 0.137 | m | 0.0 | What is the diameter of the model of Europa in meters? |
| 403 | S2 | 0.5 | 10 | m | 0.0 | What is the height of the ball return opening in meters? |
| 1129 | S3 | 12.5 | 0.72 | m | 0.0 | What is the vertical depth (thickness) of the open roof frame (top ed… |
| 501 | D2 | 13.74 | 1.242 | m/s | 0.0 | What is the average orbital speed of the model of Europa in m/s? |
| 2164 | S2 | 12.5 | 1.2 | cm/s | 0.0 | What is the average velocity of the saw cutting the block in cm/s? |
| 500 | D2 | 17.4 | 1.932 | m/s | 0.0 | What is the average orbital speed of the model of Io in m/s? |
