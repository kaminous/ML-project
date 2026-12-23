import os

import pandas as pd

from evaluation.ablation import VARIANTS
from evaluation.evaluate import METRICS, Evaluator, load_predictions
from evaluation.statistical_analysis import compare_to_reference, summarize_systems
from experiments.run_inference import run_system
from utils.preprocessing import load_split


def run_ablation(cfg, limit=None, variants=None, use_bertscore=True):
    from agents.pipeline import make_embedder, make_nli
    shared = {"embedder": make_embedder(cfg), "nli": make_nli(cfg)}   # reward/agent models shared across variants
    names = [f"coheratext@{v}" for v in (variants or VARIANTS)]
    for n in names:
        run_system(cfg, n, "test", limit, shared)
    ev = Evaluator(cfg, use_bertscore=use_bertscore)
    by_id = {s.cluster_id: s for s in load_split(cfg, "test")}
    df = pd.concat([ev.evaluate(n, load_predictions(cfg, n), by_id) for n in names], ignore_index=True)
    outdir = os.path.join(cfg["paths"]["outputs"], "metrics")
    ms = [m for m in METRICS if m in df]
    e = cfg["evaluation"]
    summarize_systems(df, ms, e["bootstrap_samples"], e["alpha"]).to_csv(os.path.join(outdir, "ablation_summary.csv"), index=False)
    compare_to_reference(df, "coheratext@full", ms, e["bootstrap_samples"], e["alpha"]).to_csv(
        os.path.join(outdir, "ablation_vs_full.csv"), index=False)
    return df
