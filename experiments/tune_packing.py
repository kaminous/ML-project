"""Justify Agent-1 weights/thresholds: random search maximising ROUGE-1/2 RECALL of the packed text vs the
reference on the VALIDATION split (no generator needed, no test data touched). Writes outputs/metrics/packing_search.csv."""
import copy
import os

import numpy as np
import pandas as pd
from rouge_score import rouge_scorer
from tqdm import tqdm

from agents.hamilton_packing import HamiltonPackingAgent, render_flat
from agents.pipeline import make_embedder, make_token_counter
from utils.preprocessing import load_split


def tune_packing(cfg, n_trials=30, n_samples=100, seed=0):
    rng = np.random.RandomState(seed)
    emb = make_embedder(cfg)
    counter = make_token_counter(cfg)
    val = load_split(cfg, "val")[:n_samples]
    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2"], use_stemmer=True)
    rows = []
    for t in range(n_trials + 1):
        pk = copy.deepcopy(cfg["packing"])
        if t > 0:   # trial 0 = current config
            w = rng.dirichlet(np.ones(5))
            pk["weights"] = dict(zip(["relevance", "density", "textrank", "lead", "crossdoc"], map(float, w)))
            pk["mmr_lambda"] = float(rng.uniform(0.5, 1.0))
            pk["tau_redundancy"] = float(rng.uniform(0.7, 0.95))
        agent = HamiltonPackingAgent(emb, pk, counter)
        r1, r2 = [], []
        for s in tqdm(val, desc=f"trial {t}", leave=False):
            sel = agent.pack(s.documents)["selected"]
            sc_ = sc.score(s.reference, render_flat(sel))
            r1.append(sc_["rouge1"].recall)
            r2.append(sc_["rouge2"].recall)
        rows.append({"trial": t, **{f"w_{k}": v for k, v in pk["weights"].items()}, "mmr_lambda": pk["mmr_lambda"],
                     "tau_redundancy": pk["tau_redundancy"], "rouge1_recall": np.mean(r1), "rouge2_recall": np.mean(r2)})
    df = pd.DataFrame(rows).sort_values("rouge2_recall", ascending=False)
    df.to_csv(os.path.join(cfg["paths"]["outputs"], "metrics", "packing_search.csv"), index=False)
    return df
