"""Redundancy, coherence proxy and length statistics."""
import re

import numpy as np

from utils.preprocessing import split_sentences


def ngram_repeat(text, n=3):
    t = re.findall(r"\w+", text.lower())
    g = [tuple(t[i:i + n]) for i in range(len(t) - n + 1)]
    return 0.0 if not g else 1.0 - len(set(g)) / len(g)


def redundancy_metrics(summary, embedder, tau=0.75):
    s = split_sentences(summary, 3) or [summary]
    if len(s) > 1:
        E = embedder.encode(s)
        S = E @ E.T
        iu = np.triu_indices(len(s), 1)
        pair = float(np.mean(S[iu] >= tau))
        coh = float(np.clip(np.sum(E[:-1] * E[1:], 1), 0, 1).mean())
    else:
        pair, coh = 0.0, float("nan")
    return {"redundancy_pairs": pair, "trigram_repeat": ngram_repeat(summary),
            "coherence_adjacent_sim": coh,       # PROXY only: not a validated coherence metric
            "n_words": len(summary.split()), "n_sentences": len(s)}
