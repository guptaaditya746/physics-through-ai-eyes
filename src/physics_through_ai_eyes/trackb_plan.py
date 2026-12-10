"""Configuration constants for a learning reproduction of the published Track B recipe.

This file records method choices from the linked ComTrackB report. It does not
contain their implementation, trained weights, data, or claimed submission result.
"""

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
INFERENCE = {
    "frames": 32,
    "frames_per_second": 2,
    "max_pixels": 262144,
    "greedy": True,
    "max_new_tokens": 64,
    "per_item_independent": True,
    "retry_limit": 1,
}

SOURCE = "https://github.com/SuperCuteCC/ComTrackB"
