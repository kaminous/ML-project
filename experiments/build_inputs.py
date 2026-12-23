"""Run Agents 1+2 once per sample and cache the generator inputs (used for SFT and RL training)."""
import os

from tqdm import tqdm

from agents.pipeline import CoheraTextPipeline
from utils.preprocessing import load_split, save_jsonl


def build_inputs(cfg, split, limit=None, pipeline=None):
    pipe = pipeline or CoheraTextPipeline(cfg, load_generator=False)
    samples = load_split(cfg, split)
    if limit:
        samples = samples[:limit]
    rows = []
    for s in tqdm(samples, desc=f"agents1+2 [{split}]"):
        b = pipe.build_input(s.documents)
        if not b["input"].strip():
            continue
        rows.append({"cluster_id": s.cluster_id, "input": b["input"], "target": s.reference,
                     "units": [u.to_dict() for u in b["units"]],
                     "n_conflicts": len(b["rep"].conflicts) if b["rep"] else 0})
    path = os.path.join(cfg["paths"]["processed"], f"agent_inputs_{split}.jsonl")
    save_jsonl(rows, path)
    return path, rows
