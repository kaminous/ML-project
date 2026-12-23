"""Agent 1 - Hamilton Packing Agent.

NOTE: "Hamilton Packing" is this project's own name, not a published algorithm. Concretely it is a
budgeted, diversity-aware extractive selector:
  1. split every document into sentences (source id kept),
  2. embed with Sentence-BERT,
  3. score salience = weighted sum of relevance (to cluster centroid), information density,
     importance (TextRank + lead position) and cross-document frequency,
  4. greedy MMR packing under a token budget with (a) per-document quota, (b) per-document cap,
     (c) semantic-redundancy filter.
All weights/thresholds are configurable (see experiments/tune_packing.py to justify them).
"""
from collections import defaultdict

import numpy as np

from agents.types import SentenceUnit
from utils.preprocessing import split_sentences
from utils.text import content_tokens, extract_entities, get_numbers


def _minmax(x):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x
    lo, hi = x.min(), x.max()
    return np.zeros_like(x) if hi - lo < 1e-9 else (x - lo) / (hi - lo)


class HamiltonPackingAgent:
    def __init__(self, embedder, cfg, count_tokens=None):
        self.emb, self.cfg = embedder, cfg
        self.count_tokens = count_tokens or (lambda t: int(len(t.split()) * 1.35) + 1)

    # -- step 1 ---------------------------------------------------------------------------------
    def segment(self, documents):
        units = []
        for d, doc in enumerate(documents):
            for s, sent in enumerate(split_sentences(doc, min_words=self.cfg.get("min_sentence_words", 5))):
                units.append(SentenceUnit(doc_id=d, sent_id=s, text=sent, n_tokens=self.count_tokens(sent)))
        return units

    # -- step 3 ---------------------------------------------------------------------------------
    def _salience(self, units, E, S):
        c, n = self.cfg, len(units)
        doc = np.array([u.doc_id for u in units])
        n_docs = len(set(doc.tolist()))
        centroid = E.mean(0)
        centroid /= (np.linalg.norm(centroid) + 1e-9)
        relevance = E @ centroid
        density = []
        for u in units:
            toks = u.text.split()
            n_ent = len(extract_entities(u.text)) + len(get_numbers(u.text))
            d = (len(content_tokens(u.text)) + 2 * n_ent) / max(1, len(toks))
            density.append(d * min(1.0, len(toks) / 15.0))
        # TextRank (power iteration on the thresholded similarity graph)
        W = np.clip(S, 0, None)
        np.fill_diagonal(W, 0)
        W[W < c.get("textrank_min_sim", 0.2)] = 0
        rs = W.sum(1, keepdims=True)
        P = np.where(rs > 0, W / np.maximum(rs, 1e-9), 1.0 / n)
        pr = np.full(n, 1.0 / n)
        for _ in range(30):
            pr = 0.15 / n + 0.85 * (P.T @ pr)
        lead = np.array([1.0 / np.sqrt(1 + u.sent_id) for u in units])
        crossdoc = np.zeros(n)
        if n_docs > 1:
            for d in set(doc.tolist()):
                mx = S[:, doc == d].max(1)
                crossdoc += ((mx >= c.get("tau_crossdoc", 0.6)) & (doc != d)).astype(float)
            crossdoc /= (n_docs - 1)
        comps = {"relevance": _minmax(relevance), "density": _minmax(density), "textrank": _minmax(pr),
                 "lead": _minmax(lead), "crossdoc": crossdoc}
        w = c["weights"]
        tot = sum(w.values())
        score = sum(w[k] * comps[k] for k in comps) / tot
        for i, u in enumerate(units):
            u.score = float(score[i])
            u.components = {k: float(v[i]) for k, v in comps.items()}

    # -- steps 4-8 ------------------------------------------------------------------------------
    def pack(self, documents, budget_tokens=None):
        c = self.cfg
        units = self.segment(documents)
        if not units:
            return {"selected": [], "embeddings": np.zeros((0, 1)), "all_units": [], "stats": {"n_sentences": 0}}
        E = self.emb.encode([u.text for u in units])
        S = E @ E.T
        self._salience(units, E, S)
        n = len(units)
        budget = budget_tokens or c["budget_tokens"]
        n_docs = len({u.doc_id for u in units})
        tok = np.array([u.n_tokens for u in units])
        score = np.array([u.score for u in units])
        use_red = c.get("use_redundancy_filter", True)
        lam = c.get("mmr_lambda", 0.7) if use_red else 1.0
        tau_red = c.get("tau_redundancy", 0.82)
        cap = budget * (c.get("max_doc_share", 0.5) if n_docs >= 3 else 1.0)
        sel = np.zeros(n, bool)
        max_sim = np.full(n, -1.0)
        used = 0
        doc_used = defaultdict(int)

        def try_add(i):
            nonlocal used, max_sim
            if sel[i] or used + tok[i] > budget or doc_used[units[i].doc_id] + tok[i] > cap:
                return False
            if use_red and max_sim[i] >= tau_red:
                return False
            sel[i] = True
            used += tok[i]
            doc_used[units[i].doc_id] += tok[i]
            max_sim = np.maximum(max_sim, S[i])
            return True

        order = np.argsort(-score)
        for d in sorted({u.doc_id for u in units}):          # diversity: per-document quota
            got = 0
            for i in order:
                if got >= c.get("min_per_doc", 1):
                    break
                if units[i].doc_id == d and try_add(i):
                    got += 1
        while True:                                          # MMR fill
            avail = (~sel) & (used + tok <= budget)
            if not avail.any():
                break
            mmr = lam * score - (1 - lam) * np.maximum(max_sim, 0)
            mmr[~avail] = -np.inf
            added = False
            for i in np.argsort(-mmr):
                if not np.isfinite(mmr[i]):
                    break
                if try_add(i):
                    added = True
                    break
            if not added:
                break
        idx = sorted(np.where(sel)[0], key=lambda i: (units[i].doc_id, units[i].sent_id))
        return {"selected": [units[i] for i in idx], "embeddings": E[idx], "all_units": units,
                "stats": {"n_sentences": n, "n_selected": len(idx), "tokens_used": int(used), "budget": budget,
                          "docs_covered": len({units[i].doc_id for i in idx}), "n_docs": n_docs}}

    def naive_select(self, documents, budget_tokens=None):
        """Used for the 'without Hamilton Packing' ablation: round-robin lead sentences under the same budget."""
        budget = budget_tokens or self.cfg["budget_tokens"]
        by_doc = defaultdict(list)
        for u in self.segment(documents):
            by_doc[u.doc_id].append(u)
        ptr = {d: 0 for d in by_doc}
        sel, used, progressed = [], 0, True
        while progressed:
            progressed = False
            for d in sorted(by_doc):
                if ptr[d] < len(by_doc[d]):
                    u = by_doc[d][ptr[d]]
                    ptr[d] += 1
                    progressed = True
                    if used + u.n_tokens <= budget:
                        sel.append(u)
                        used += u.n_tokens
        sel.sort(key=lambda u: (u.doc_id, u.sent_id))
        return sel


def render_flat(units):
    """Plain concatenation (no aggregation): documents in order, one line per document."""
    by_doc = defaultdict(list)
    for u in units:
        by_doc[u.doc_id].append(u.text)
    return "\n".join(" ".join(v) for _, v in sorted(by_doc.items()))
