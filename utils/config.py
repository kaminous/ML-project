"""Config loading, seeding, path helpers."""
import os
import random

import numpy as np
import yaml


def load_config(path="configs/default.yaml", overrides=None):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:
        key, _, val = item.partition("=")
        set_nested(cfg, key.strip(), yaml.safe_load(val))
    return cfg


def set_nested(cfg, dotted, value):
    parts = dotted.split(".")
    d = cfg
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = value


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def ensure_dirs(cfg):
    for v in cfg["paths"].values():
        os.makedirs(v, exist_ok=True)
    os.makedirs(os.path.join(cfg["paths"]["outputs"], "predictions"), exist_ok=True)
    os.makedirs(os.path.join(cfg["paths"]["outputs"], "metrics"), exist_ok=True)
    os.makedirs(os.path.join(cfg["paths"]["outputs"], "logs"), exist_ok=True)
    os.makedirs(os.path.join(cfg["paths"]["outputs"], "figures"), exist_ok=True)


def get_device():
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def infer_dtype(device=None):
    """bf16 on Ampere+ (RTX 30xx), fp16 otherwise on CUDA, fp32 on CPU."""
    import torch
    device = device or get_device()
    if device != "cuda":
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
