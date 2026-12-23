"""Produce predictions for any system with one protocol:  baseline names, <name>_ft, coheratext[_sft][@variant]."""
import os
import time

from tqdm import tqdm

from evaluation.ablation import VARIANTS
from models.registry import BASELINES
from utils.logging import ResourceTracker, get_logger
from utils.preprocessing import load_jsonl, load_split

log = get_logger()


def pred_path(cfg, system):
    return os.path.join(cfg["paths"]["outputs"], "predictions", f"{system.replace('@', '_')}.jsonl")


def _make_predictor(cfg, system, shared=None):
    shared = shared or {}
    if system.startswith("coheratext"):
        from agents.pipeline import CoheraTextPipeline
        base, _, variant = system.partition("@")
        variant = variant or "full"
        v = VARIANTS[variant]
        ckpt_kind = "sft" if base == "coheratext_sft" else v["ckpt"]
        ckpt = cfg["generator"]["checkpoint_" + ckpt_kind]
        if not os.path.isdir(ckpt):
            raise FileNotFoundError(f"Missing checkpoint {ckpt}. Train it first (main.py sft / rl).")
        pipe = CoheraTextPipeline(cfg, ckpt, v["flags"], embedder=shared.get("embedder"), nli=shared.get("nli"))
        return lambda s: pipe.summarize(s.documents)
    from models.hf_summarizer import HFSummarizer
    ft = system.endswith("_ft")
    name = system[:-3] if ft else system
    spec = BASELINES[name]
    ckpt, max_in = None, spec["practical"]
    if ft:
        ckpt = os.path.join(cfg["paths"]["checkpoints"], f"baseline_{name}")
        max_in = spec["ft_max_input"]
        if not os.path.isdir(ckpt):
            raise FileNotFoundError(f"Missing fine-tuned baseline {ckpt}. Run: python main.py sft --target {name}")
    m = HFSummarizer(name, spec, cfg["baseline_generation"], checkpoint=ckpt, max_input=max_in)
    return lambda s: {"prediction": m.summarize(s.documents), "extra": {}}


def run_system(cfg, system, split="test", limit=None, shared=None):
    out = pred_path(cfg, system)
    done = {r["cluster_id"] for r in load_jsonl(out)} if os.path.exists(out) else set()
    samples = load_split(cfg, split)
    limit = limit or cfg["evaluation"].get("test_limit")
    if limit:
        samples = samples[:limit]
    todo = [s for s in samples if s.cluster_id not in done]
    if not todo:
        log.info(f"[{system}] already complete ({len(done)} predictions)")
        return out
    predict = _make_predictor(cfg, system, shared)
    import json
    with open(out, "a", encoding="utf-8") as f:
        for s in tqdm(todo, desc=system):
            with ResourceTracker() as rt:
                res = predict(s)
            rec = {"cluster_id": s.cluster_id, "system": system, "prediction": res["prediction"],
                   "time_s": rt.seconds, "peak_gpu_mb": rt.peak_gpu_mb, "extra": res.get("extra", {})}
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            f.flush()
    return out
