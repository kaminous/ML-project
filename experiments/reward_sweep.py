"""Justify reward weights: short SCST runs from the SFT checkpoint for several weight settings, compared on the
VALIDATION split with metrics that are independent of the reward (ROUGE-L, entity hallucination, length).
You choose the weights from outputs/metrics/reward_sweep.csv; nothing is selected automatically."""
import copy
import os

import numpy as np
import pandas as pd

from agents.pipeline import make_embedder, make_nli
from evaluation.factuality import FactualityEvaluator
from reinforcement_learning.reward_function import RewardFunction
from reinforcement_learning.scst_trainer import train_scst
from utils.preprocessing import load_jsonl, load_split

CANDIDATES = {
    "default": {},
    "fact_heavy": {"factuality": 0.6, "relevance": 0.15, "coverage": 0.1},
    "coverage_heavy": {"coverage": 0.45, "factuality": 0.2},
    "no_redundancy_penalty": {"redundancy": 0.0},
    "no_factuality": {"factuality": 0.0},
}


def reward_sweep(cfg, steps=150):
    from reinforcement_learning.policy import GeneratorPolicy
    emb, nli = make_embedder(cfg), make_nli(cfg)
    tr = load_jsonl(os.path.join(cfg["paths"]["processed"], "agent_inputs_train.jsonl"))
    va = load_jsonl(os.path.join(cfg["paths"]["processed"], "agent_inputs_val.jsonl"))
    docs_by_id = {s.cluster_id: s.documents for s in load_split(cfg, "val")}
    rows = []
    for name, delta in CANDIDATES.items():
        c = copy.deepcopy(cfg)
        c["reward"]["weights"].update(delta)
        out = os.path.join(cfg["paths"]["checkpoints"], f"sweep_{name}")
        res = train_scst(c, RewardFunction(emb, nli, c["reward"]), tr, va, out, steps=steps,
                         log_name=f"sweep_{name}")
        # independent check on val: greedy summaries from the sweep checkpoint
        pol = GeneratorPolicy(out)
        fe = FactualityEvaluator(emb, nli)
        ent, words = [], []
        for r in va[:40]:
            enc = pol.encode([r["input"]], cfg["generator"]["max_input_tokens"])
            txt = pol.decode(pol.greedy(enc, cfg["rl"]["max_new_tokens"]))[0]
            ent.append(fe.score(txt, fe.prepare_source(docs_by_id[r["cluster_id"]]))["entity_hallucination_rate"])
            words.append(len(txt.split()))
        rows.append({"candidate": name, **{f"w_{k}": v for k, v in c["reward"]["weights"].items()},
                     "val_rougeL": res["initial_val"]["rougeL"] if not res["history"] else res["history"][-1][1]["rougeL"],
                     "val_reward_final": res["history"][-1][1]["total"] if res["history"] else None,
                     "entity_halluc_rate": float(np.mean(ent)), "mean_words": float(np.mean(words))})
        del pol
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(cfg["paths"]["outputs"], "metrics", "reward_sweep.csv"), index=False)
    return df
