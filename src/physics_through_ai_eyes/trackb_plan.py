"""Configuration constants for a learning reproduction of the published Track B recipe.

This file records method choices from the linked ComTrackB report. It does not
contain their implementation, trained weights, data, or claimed submission result.
"""

# Public base checkpoint named in the ComTrackB report (its card declares Apache-2.0
# and names Qwen/Qwen3.5-4B as the upstream model).
BASE_MODEL_ID = "MirroS-Lab/Code-as-World-VL-4B"
BASE_MODEL_REVISION = "104afb28b4f1eee1d1131a50281be590e930babb"
LORA = {
    "rank": 16,
    "alpha": 32,
    "dropout": 0.05,
    "bias": "none",
    "target_modules": (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "up_proj", "gate_proj", "down_proj",
        "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
    ),
}
TRAINING = {
    "epochs": 1,
    "learning_rate": 2e-5,
    "gradient_accumulation_steps": 8,
    "seed": 1,
    "answer_only_loss": True,
    "teacher_labels_are_pseudo_labels": True,
}
# The report states that training read each item as 16 decoded frames.
TRAINING_VIDEO = {"frames": 16, "max_pixels": 262144}
INFERENCE = {
    "frames": 32,
    "frames_per_second": 2,
    "max_pixels": 262144,
    "greedy": True,
    "max_new_tokens": 64,
    "thinking_disabled_with_empty_think_block": True,
    "per_item_independent": True,
    "retry_limit": 1,
}

SOURCE = "https://github.com/SuperCuteCC/ComTrackB"
