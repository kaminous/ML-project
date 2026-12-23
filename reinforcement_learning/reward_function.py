"""Composite reward  R = w1*Fact + w2*Cov + w3*Coh + w4*Rel - w5*Red - w6*Len   (all components in [0, 1]).

Reward models (MiniLM embeddings + small NLI) are deliberately different from the EVALUATION models
(mpnet + DeBERTa-base-NLI, QAGS/FactCC...) so that the final evaluation is not circular.
Components are PROXIES; they are logged separately so reward hacking can be spotted.
"""
import re

import numpy as np

from utils.preprocessing import split_sentences


def repeated_ngram_ratio(text, n=3):
    toks = re.findall(r"\w+", text.lower())
    grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    return 0.0 if not grams else 1.0 - len(set(grams)) / len(grams)


class RewardFunction:
    def __init__(self, embedder, nli, cfg):
        self.emb, self.nli, self.cfg = embedder, nli, cfg
        self.w = cfg["weights"]

    def __call__(self, summaries, unit_texts, unit_scores, references=None):
        """summaries: list[str]; unit_texts/unit_scores: per-sample lists of the packed source sentences
        (the generator's evidence); references: optional list[str] (used for relevance when given)."""
        c, B = self.cfg, len(summaries)
        references = references or [None] * B
        sents = [split_sentences(s, min_words=3) or ([s.strip()] if s.strip() else []) for s in summaries]
        U = [self.emb.encode(u) for u in unit_texts]
        Sm = [self.emb.encode(s) for s in sents]
        # --- factuality: max entailment of each summary sentence against its top-k most similar source sentences
        prem, hyp, owner = [], [], []
        k = c.get("nli_top_k", 3)
        for b in range(B):
            if len(Sm[b]) == 0 or len(U[b]) == 0:
                continue
            sim = Sm[b] @ U[b].T
            for si in range(len(sents[b])):
                for ui in np.argsort(-sim[si])[:k]:
                    prem.append(unit_texts[b][ui])
                    hyp.append(sents[b][si])
                    owner.append((b, si))
        probs = self.nli.probs(prem, hyp) if prem else np.zeros((0, 3))
        ent = {}
        for (b, si), p in zip(owner, probs):
            ent[(b, si)] = max(ent.get((b, si), 0.0), float(p[1]))
        out = []
        for b in range(B):
            n_s = len(sents[b])
            if n_s == 0:
                out.append({"factuality": 0, "coverage": 0, "coherence": 0, "relevance": 0, "redundancy": 1,
                            "length": 1, "total": -1.0})
                continue
            fact = float(np.mean([ent.get((b, si), 0.0) for si in range(n_s)]))
            # coverage: salience-weighted soft fraction of packed source sentences expressed in the summary
            lo, hi = c.get("coverage_lo", 0.3), c.get("coverage_hi", 0.7)
            if len(U[b]):
                mx = (U[b] @ Sm[b].T).max(1)
                w = np.asarray(unit_scores[b], dtype=float) + 1e-6
                cov = float(np.sum(w / w.sum() * np.clip((mx - lo) / (hi - lo), 0, 1)))
            else:
                cov = 0.0
            # coherence proxy: mean similarity of adjacent sentences (single sentence -> 0)
            if n_s > 1:
                adj = np.sum(Sm[b][:-1] * Sm[b][1:], axis=1)
                coh = float(np.clip(adj, 0, 1).mean())
            else:
                coh = 0.0
            # relevance: similarity of the whole summary to the reference (or to the evidence centroid)
            se = self.emb.encode([summaries[b]])[0]
            if references[b]:
                tgt = self.emb.encode([references[b]])[0]
            elif len(U[b]):
                tgt = U[b].mean(0)
                tgt = tgt / (np.linalg.norm(tgt) + 1e-9)
            else:
                tgt = se
            rel = float(np.clip(se @ tgt, 0, 1))
            # redundancy penalty
            if n_s > 1:
                sim = Sm[b] @ Sm[b].T
                iu = np.triu_indices(n_s, 1)
                pair = float(np.mean(sim[iu] >= c.get("redundancy_tau", 0.75)))
            else:
                pair = 0.0
            red = 0.5 * pair + 0.5 * repeated_ngram_ratio(summaries[b])
            nw = len(summaries[b].split())
            mn, mxw = c.get("min_words", 50), c.get("max_words", 250)
            ln = (mn - nw) / mn if nw < mn else ((nw - mxw) / mxw if nw > mxw else 0.0)
            ln = float(np.clip(ln, 0, 1))
            w = self.w
            total = (w["factuality"] * fact + w["coverage"] * cov + w["coherence"] * coh + w["relevance"] * rel
                     - w["redundancy"] * red - w["length"] * ln)
            out.append({"factuality": fact, "coverage": cov, "coherence": coh, "relevance": rel,
                        "redundancy": red, "length": ln, "total": float(total)})
        return out
