"""Agent 2 - Cross-Document Aggregation Agent (non-learned; embeddings + NLI + rules).

Pipeline: entity extraction -> entity alignment -> cross-document attention (support) -> claim grouping
-> redundancy merging (provenance kept) -> contradiction detection (NLI + numeric check) ->
structured, source-attributed text serialisation for the generator.

Contradictions are NEVER dropped: both claims are written into the generator input as a [CONFLICT ...]
line with source ids and a status (unresolved / majority-minority).
"""
from collections import Counter

import numpy as np

from agents.types import AggregatedRepresentation, ClaimGroup, Conflict
from utils.text import extract_entities, get_numbers, normalize_entity

_CONN = {"of", "the", "de", "for"}


def align_entities(entity_lists):
    """Map normalised surface forms to a canonical form ('modi' -> 'narendra modi').
    Multi-token names merge into a superset name; single tokens merge only into short person-like names
    (so 'india' is NOT merged into 'bank of india')."""
    freq = Counter(e for es in entity_lists for e in es)
    ents = sorted(freq, key=lambda e: (-len(e.split()), -freq[e]))
    canon, mapping = [], {}
    for e in ents:
        t = set(e.split())
        cands = []
        for c in canon:
            ct = c.split()
            if len(t) >= 2 and t <= set(ct):
                cands.append(c)
            elif len(t) == 1 and len(ct) <= 3 and not (set(ct) & _CONN) and ct[-1] in t:
                cands.append(c)
        if cands:
            mapping[e] = max(cands, key=lambda c: freq[c])
        else:
            mapping[e] = e
            canon.append(e)
    return mapping


class CrossDocumentAggregationAgent:
    def __init__(self, embedder, nli, cfg):
        self.emb, self.nli, self.cfg = embedder, nli, cfg

    # ------------------------------------------------------------------------------------------
    def aggregate(self, units, embeddings=None):
        c, n = self.cfg, len(units)
        if n == 0:
            return AggregatedRepresentation([], [], "", {"n_units": 0})
        E = embeddings if embeddings is not None and len(embeddings) == n else self.emb.encode([u.text for u in units])
        S = E @ E.T
        doc = np.array([u.doc_id for u in units])

        # entity extraction + alignment
        raw = [[e for e in (normalize_entity(x) for x in extract_entities(u.text)) if e] for u in units]
        canon = align_entities(raw)
        uents = [sorted({canon[e] for e in es}) for es in raw]
        dfreq = Counter(e for es in uents for e in set(es))
        hubs = {e for e, k in dfreq.items() if k / n > c.get("hub_entity_ratio", 0.5)}
        gate = [set(es) - hubs for es in uents]
        nums = [get_numbers(u.text) for u in units]

        # cross-document attention: softmax over similarities to sentences of OTHER documents
        T = c.get("attention_temperature", 0.1)
        M = np.where(doc[:, None] == doc[None, :], -np.inf, S)
        finite = np.isfinite(M).any(1)
        A = np.zeros_like(S)
        if finite.any():
            Z = np.where(np.isfinite(M), M / T, -np.inf)
            Z = Z - np.max(np.where(np.isfinite(Z), Z, -1e9), axis=1, keepdims=True)
            ex = np.where(np.isfinite(Z), np.exp(Z), 0.0)
            A = ex / np.maximum(ex.sum(1, keepdims=True), 1e-9)
        attn_support = (A * np.where(np.isfinite(M), S, 0.0)).sum(1)   # attention-weighted cross-doc agreement

        # grouping (union-find)
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        tg, tge = c.get("tau_group", 0.62), c.get("tau_group_entity", 0.45)
        for i in range(n):
            for j in range(i + 1, n):
                if S[i, j] >= tg or (S[i, j] >= tge and gate[i] & gate[j]):
                    parent[find(i)] = find(j)

        conflicts = self._detect_conflicts(units, S, doc, gate, nums, find) if c.get("detect_contradictions", True) else []
        protected = {x for cf in conflicts for x in (cf.a, cf.b)}

        comps = {}
        for i in range(n):
            comps.setdefault(find(i), []).append(i)
        groups, n_merged = [], 0
        for gid, members in enumerate(sorted(comps.values(), key=lambda m: min(m)), start=1):
            ms = sorted(members, key=lambda i: -units[i].score)
            kept = []
            for m in ms:
                if kept and c.get("dedupe", True) and m not in protected:
                    near = max(S[m, k] for k in kept) >= c.get("tau_dup", 0.88)
                    new_info = (nums[m] - set().union(*[nums[k] for k in kept])) or \
                               (set(uents[m]) - set().union(*[set(uents[k]) for k in kept]))
                    if near and not new_info:
                        n_merged += 1
                        continue
                if len(kept) >= c.get("max_per_group", 3) and m not in protected:
                    n_merged += 1
                    continue
                kept.append(m)
            docs = sorted({int(doc[m]) for m in members})
            prio = float(np.mean([units[k].score for k in kept])) * (1 + 0.5 * len(docs)) + 0.25 * float(
                np.mean(attn_support[members]))
            groups.append(ClaimGroup(gid, [units[k] for k in kept], [units[m] for m in members],
                                     sorted({e for m in members for e in uents[m]}), docs, prio))
        by_idx = {}
        for g, members in zip(groups, sorted(comps.values(), key=lambda m: min(m))):
            for m in members:
                by_idx[m] = g
        for cf in conflicts:
            by_idx[cf.a].conflicts.append(cf)

        if c.get("order", "importance") == "importance":
            groups.sort(key=lambda g: -g.priority)
        else:
            groups.sort(key=lambda g: min(u.key for u in g.members))
        text = self._serialize(groups, units)
        stats = {"n_units": n, "n_groups": len(groups), "n_conflicts": len(conflicts), "n_merged_duplicates": n_merged,
                 "n_entities_aligned": len(set(canon.values())), "n_multi_doc_groups": sum(len(g.doc_ids) > 1 for g in groups)}
        return AggregatedRepresentation(groups, conflicts, text, stats)

    # ------------------------------------------------------------------------------------------
    def _detect_conflicts(self, units, S, doc, gate, nums, find):
        c, n = self.cfg, len(units)
        cand = [(S[i, j], i, j) for i in range(n) for j in range(i + 1, n)
                if doc[i] != doc[j] and S[i, j] >= c.get("tau_conflict_candidate", 0.5)]
        cand.sort(reverse=True)
        per, picked = Counter(), []
        for s, i, j in cand:
            if per[i] >= c.get("max_pairs_per_unit", 3) or per[j] >= c.get("max_pairs_per_unit", 3):
                continue
            picked.append((s, i, j))
            per[i] += 1
            per[j] += 1
            if len(picked) >= c.get("max_pairs_total", 120):
                break
        if not picked:
            return []
        ta = [units[i].text for _, i, j in picked]
        tb = [units[j].text for _, i, j in picked]
        pf = self.nli.probs(ta, tb)
        pr = self.nli.probs(tb, ta)
        contra = np.maximum(pf[:, 0], pr[:, 0])
        out = []
        for k, (s, i, j) in enumerate(picked):
            nli_flag = contra[k] >= c.get("nli_conflict_threshold", 0.7)
            a, b = nums[i], nums[j]
            num_flag = bool(a - b) and bool(b - a) and (
                (s >= c.get("tau_numeric", 0.65) and bool(gate[i] & gate[j])) or s >= 0.8)
            if not (nli_flag or num_flag):
                continue
            kind = "nli+numeric" if (nli_flag and num_flag) else ("nli" if nli_flag else "numeric")
            cf = Conflict(i, j, int(doc[i]), int(doc[j]), units[i].text, units[j].text, kind,
                          float(max(contra[k], 0.0 if not num_flag else 0.5)))
            sup = lambda x: len({int(doc[m]) for m in range(n) if S[m, x] >= c.get("tau_group", 0.62)} | {int(doc[x])})
            cf.support_a, cf.support_b = sup(i), sup(j)
            margin = c.get("majority_margin", 2)
            cf.status = ("majority_a" if cf.support_a - cf.support_b >= margin
                         else "majority_b" if cf.support_b - cf.support_a >= margin else "unresolved")
            out.append(cf)
        return out

    # ------------------------------------------------------------------------------------------
    @staticmethod
    def _serialize(groups, units):
        conflict_units = {id(units[x]) for g in groups for cf in g.conflicts for x in (cf.a, cf.b)}
        lines = []
        for g in groups:
            body = [u for u in g.kept if id(u) not in conflict_units]
            if body:
                docs = ",".join(str(d + 1) for d in g.doc_ids)
                lines.append(f"[G{g.gid} | docs {docs}] " + " ".join(u.text for u in body))
            for cf in g.conflicts:
                if cf.status == "unresolved":
                    head = "[CONFLICT unresolved]"
                elif cf.status == "majority_a":
                    head = f"[CONFLICT majority doc {cf.a_doc + 1} vs minority doc {cf.b_doc + 1}]"
                else:
                    head = f"[CONFLICT majority doc {cf.b_doc + 1} vs minority doc {cf.a_doc + 1}]"
                lines.append(f"{head} (doc {cf.a_doc + 1}) {cf.a_text} (doc {cf.b_doc + 1}) {cf.b_text}")
        return "\n".join(lines)
