"""Ablation variants (spec section 6). 'no_rl' swaps the RL checkpoint for the SFT checkpoint.
CAVEAT: variants other than 'no_rl' change the generator INPUT at inference time while the generator stays the one
trained on the full-pipeline input (inference-time ablation). Retraining per variant is the stricter test
(see README 'Ablation caveat')."""
VARIANTS = {
    "full": {"flags": {}, "ckpt": "rl"},
    "no_packing": {"flags": {"use_packing": False}, "ckpt": "rl"},
    "no_aggregation": {"flags": {"use_aggregation": False}, "ckpt": "rl"},
    "no_rl": {"flags": {}, "ckpt": "sft"},
    "no_contradiction": {"flags": {"use_contradiction": False}, "ckpt": "rl"},
    "no_redundancy_filter": {"flags": {"use_redundancy_filter": False}, "ckpt": "rl"},
}
