| comparison | A | B | A - B | paired 95% | p (two-sided) |
| --- | --- | --- | --- | --- | --- |
| context vs question only | `sweep_ctx_f16_p262144` | `sweep_q_f16_p262144` | +0.036 | [-0.015, +0.084] | 0.155 |
| context vs question only | `sweep_ctx_f16_p524288` | `sweep_q_f16_p524288` | +0.009 | [-0.035, +0.055] | 0.727 |
| context vs question only | `sweep_ctx_f32_p262144` | `sweep_q_f32_p262144` | +0.022 | [-0.025, +0.070] | 0.388 |
| context vs question only | `sweep_ctx_f32_p524288` | `sweep_q_f32_p524288` | +0.021 | [-0.026, +0.069] | 0.402 |
| context vs question only | `sweep_ctx_f48_p262144` | `sweep_q_f48_p262144` | +0.028 | [-0.023, +0.080] | 0.282 |
| context vs question only | `sweep_ctx_f48_p524288` | `sweep_q_f48_p524288` | +0.029 | [-0.022, +0.078] | 0.268 |
| distilled LoRA vs base, same settings | `distill_ctx_f32_p262144` | `sweep_ctx_f32_p262144` | +0.092 | [+0.041, +0.142] | 0.001 |
| 48 vs 16 frames (context) | `sweep_ctx_f48_p262144` | `sweep_ctx_f16_p262144` | +0.001 | [-0.030, +0.030] | 0.920 |
| 524k vs 262k pixels (context, 32 frames) | `sweep_ctx_f32_p524288` | `sweep_ctx_f32_p262144` | +0.004 | [-0.015, +0.025] | 0.677 |
