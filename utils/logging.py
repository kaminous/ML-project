"""Logging, JSONL experiment logs and resource tracking."""
import json
import logging
import os
import time


def get_logger(name="coheratext", level=logging.INFO, log_file=None):
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(level)
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(h)
    if log_file and not any(isinstance(h, logging.FileHandler) for h in logger.handlers):
        os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
        logger.addHandler(logging.FileHandler(log_file, encoding="utf-8"))
    return logger


class JsonlLogger:
    """Append-only JSONL experiment log (one dict per line, timestamped)."""

    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def log(self, **kw):
        kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(kw, ensure_ascii=False, default=str) + "\n")


class ResourceTracker:
    """Context manager: wall-clock seconds and peak CUDA memory (MB)."""

    def __enter__(self):
        self.peak_gpu_mb = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                self.peak_gpu_mb = torch.cuda.max_memory_allocated() / 2 ** 20
        except Exception:
            pass
        self.seconds = time.time() - self.t0
        return False
