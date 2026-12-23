"""Reproducible event-clustering + silver-reference protocol for NewsSumm.

WHY: the NewsSumm xlsx has one row per article (newspaper, date, headline, article_text, human_summary, category) and
NO cluster/event id and NO cluster-level reference. A multi-document benchmark therefore has to be DERIVED. This module
does that deterministically (no model downloads; TF-IDF with hashing; fixed seed) and reports every filtering step.

PROTOCOL (all thresholds in configs/default.yaml -> event_clustering):
 1. keep rows with a valid date in [min_date, max_date] and >= min_article_words words;
 2. collapse EXACT duplicate articles (full-text SHA-256) - their human summaries are kept as extra member summaries;
 3. collapse NEAR duplicates (cosine >= tau_near_duplicate on headline+first-80-words TF-IDF, within window_days):
    the data contains many re-entries of one article with tiny text differences; clustering them would create fake
    multi-document samples and leak near-identical text across splits;
 4. link DISTINCT stories (tau_link <= cosine < tau_near_duplicate, within window_days); connected components = events;
 5. keep events with 2..max_docs stories and >= min_sources distinct (normalised) newspapers;
 6. reference = SILVER reference: sentence-level, redundancy-aware selection from the member human summaries
    (one summary per story). It is human-written text but NOT a human-verified cluster summary -> report it as such.
 7. split_group = month of the earliest article, so splits can be made by calendar month (limits topical leakage of
    ongoing events across train/test).
Thresholds were eyeballed on the real data with TF-IDF (see docs/DATASET_READINESS.md), not tuned against any metric.
"""
import html
import itertools
import json
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from utils.logging import get_logger
from utils.preprocessing import clean_text, split_sentences

log = get_logger()


def norm_paper(s):
    return re.sub(r"^the\s+", "", html.unescape(str(s)).casefold().strip())


def n_distinct_sources(papers, ratio=0.9):
    """Distinct newspapers after merging near-identical names ('hindu' ~ 'hindus', 'hindustan time' ~ 'hindustan times').
    'indian express' and 'new indian express' stay distinct (ratio 0.875 < 0.9) - they are different papers."""
    from difflib import SequenceMatcher
    groups = []
    for p in sorted(set(papers)):
        for g in groups:
            if SequenceMatcher(None, p, g[0]).ratio() >= ratio:
                g.append(p)
                break
        else:
            groups.append([p])
    return len(groups)


def headline_edges(rep, window):
    """Articles with the same (normalised, >=25 chars) headline within `window` days are the same story."""
    key = rep.headline.map(lambda h: re.sub(r"[^a-z0-9]", "", html.unescape(h).casefold()))
    a, b = [], []
    for _, idx in pd.Series(np.arange(len(rep))).groupby(key.values):
        if len(idx) < 2 or len(key.iloc[idx.iloc[0]]) < 25:
            continue
        idx = idx.values  # already ascending by day (rep is sorted)
        for i, j in zip(idx[:-1], idx[1:]):
            if rep.day.iloc[j] - rep.day.iloc[i] <= window:
                a.append(i); b.append(j)
    return np.array(a, int), np.array(b, int)


def tfidf_matrix(texts, min_terms=8):
    from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
    hv = HashingVectorizer(n_features=2 ** 20, ngram_range=(1, 2), alternate_sign=False, norm=None,
                           stop_words="english", dtype=np.float32)
    C = hv.transform(texts).tocsr()
    df = np.bincount(C.indices, minlength=C.shape[1])
    keep = ((df >= 2) & (df <= max(0.05 * C.shape[0], 3))).astype(np.float32)   # drop singletons + generic terms
    C = (C @ sp.diags(keep)).tocsr()
    X = TfidfTransformer(sublinear_tf=True).fit_transform(C).tocsr()
    # a document left with < min_terms informative terms (or only hash-collision terms) must not link to anything
    thin = np.diff(X.indptr) < min_terms
    if thin.any():
        X = sp.diags((~thin).astype(np.float32)) @ X
    return X.tocsr()


def window_edges(X, day, window, tau_min):
    """All pairs (i<j) with cosine >= tau_min and |day_i - day_j| <= window. `day` must be sorted ascending."""
    wk = day // 7
    bins = pd.Series(np.arange(len(day))).groupby(wk).agg(["min", "max"])
    R, C_, V = [], [], []
    for b in bins.index:
        lo, hi = int(bins.loc[b, "min"]), int(bins.loc[b, "max"]) + 1
        hi2 = int(bins.loc[b + 1, "max"]) + 1 if (b + 1) in bins.index else hi
        S = (X[lo:hi] @ X[lo:hi2].T).tocoo()
        i, j = S.row + lo, S.col + lo
        m = (S.data >= tau_min) & (j > i) & (np.abs(day[j] - day[i]) <= window)
        R.append(i[m]); C_.append(j[m]); V.append(S.data[m])
    if not R:
        return np.array([], int), np.array([], int), np.array([], np.float32)
    return np.concatenate(R), np.concatenate(C_), np.concatenate(V)


def _components(n, a, b):
    G = sp.coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    return connected_components(G, directed=False)


# ------------------------------------------------------------------------------------------ silver reference
def build_silver_reference(story_summaries, emb, target_words=110, min_words=40, lam=0.7, redundancy_sim=0.6,
                           min_summary_words=20):
    """story_summaries: list (one entry per story, in chronological order) of lists of candidate human summaries.
    Returns (reference_text or None, chosen_summary_per_story)."""
    chosen = []
    for cands in story_summaries:
        ok = [clean_text(html.unescape(c)) for c in cands if len(clean_text(c).split()) >= min_summary_words]
        if not ok:
            chosen.append(None)
            continue
        med = np.median([len(c.split()) for c in ok])
        chosen.append(min(ok, key=lambda c: abs(len(c.split()) - med)))     # most typical length (deterministic)
    sents = []                                                                 # (story_idx, sent_idx, text)
    for si, s in enumerate(chosen):
        if s:
            sents += [(si, k, t) for k, t in enumerate(split_sentences(s, 3))]
    if len({s[0] for s in sents}) < 2:
        return None, chosen
    E = emb.encode([t for _, _, t in sents])
    S = E @ E.T
    story = np.array([s[0] for s in sents])
    agree = np.zeros(len(sents))
    for i in range(len(sents)):                    # cross-source agreement: mean over OTHER stories of best match
        vals = [S[i, story == j].max() for j in set(story.tolist()) if j != story[i]]
        agree[i] = float(np.mean(vals)) if vals else 0.0
    lead = np.array([1.0 / (1 + s[1]) for s in sents])
    mm = lambda x: (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else np.zeros_like(x)
    score = 0.6 * mm(agree) + 0.4 * mm(lead)
    sel, words = [], 0
    while words < target_words:
        best, bv = None, -1e9
        for i in range(len(sents)):
            if i in sel:
                continue
            red = max([S[i, j] for j in sel], default=0.0)
            if red >= redundancy_sim:
                continue
            v = lam * score[i] - (1 - lam) * red
            if v > bv:
                best, bv = i, v
        if best is None:
            break
        sel.append(best)
        words += len(sents[best][2].split())
    sel.sort(key=lambda i: (sents[i][0], sents[i][1]))
    text = " ".join(sents[i][2] for i in sel)
    return (text if len(text.split()) >= min_words else None), chosen


# ------------------------------------------------------------------------------------------ main entry
def build_event_clusters(cfg, parquet, out_jsonl, report_path=None, audit_path=None):
    import pyarrow.parquet as pq
    from utils.embeddings import Embedder
    ec = cfg["event_clustering"]
    st = {}
    cols = ["row_id", "newspaper", "date", "headline", "lead", "art_hash", "category", "n_words_article"]
    meta = pd.read_parquet(parquet, columns=cols)
    st["rows_total"] = len(meta)
    meta = meta[(meta.date >= ec["min_date"]) & (meta.date <= ec["max_date"])]
    st["rows_after_date_filter"] = len(meta)
    meta = meta[meta.n_words_article >= ec["min_article_words"]]
    st["rows_after_min_article_words"] = len(meta)
    members_exact = meta.groupby("art_hash").row_id.apply(list)
    rep = meta.drop_duplicates("art_hash").copy()
    rep["members_exact"] = rep.art_hash.map(members_exact)
    st["unique_articles_exact"] = len(rep)
    rep["day"] = (pd.to_datetime(rep.date) - pd.Timestamp("1998-01-01")).dt.days
    rep = rep.sort_values(["day", "row_id"]).reset_index(drop=True)
    rep["paper"] = rep.newspaper.map(norm_paper)
    n = len(rep)
    log.info(f"TF-IDF over {n} unique articles ...")
    X = tfidf_matrix((rep.headline.map(html.unescape) + ". " + rep.lead.map(html.unescape)).tolist(), ec.get("min_terms", 8))
    r, c, v = window_edges(X, rep.day.values, ec["window_days"], ec["tau_link"])
    st["candidate_edges"] = int(len(v))
    nd = v >= ec["tau_near_duplicate"]
    ha, hb = headline_edges(rep, ec["window_days"])
    st["same_headline_links"] = int(len(ha))
    # the headline column is sometimes corrupted/mismatched in NewsSumm -> also detect near-duplicates on LEAD TEXT ONLY
    X2 = tfidf_matrix(rep.lead.map(html.unescape).tolist(), ec.get("min_terms", 8))
    r2, c2, _ = window_edges(X2, rep.day.values, ec["window_days"], ec["tau_near_duplicate"])
    st["lead_only_near_duplicate_links"] = int(len(r2))
    k, story = _components(n, np.concatenate([r[nd], ha, r2]), np.concatenate([c[nd], hb, c2]))
    rep["story"] = story
    st["unique_stories_after_near_duplicate_collapse"] = int(k)
    st["near_duplicate_articles_collapsed"] = int(n - k)
    lk = (v >= ec["tau_link"]) & (v < ec["tau_near_duplicate"])
    a, b = story[r[lk]], story[c[lk]]
    keep = a != b
    k2, ev = _components(k, a[keep], b[keep])
    sizes = np.bincount(ev)
    st["events_with_ge2_stories"] = int((sizes >= 2).sum())
    order = np.argsort(ev, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(sizes)])
    rep_idx = rep.groupby("story").n_words_article.idxmax()      # representative article of each story (longest)
    kept, drops = [], Counter()
    for e in np.flatnonzero(sizes >= 2):
        stories = order[bounds[e]:bounds[e + 1]]
        if len(stories) > ec["max_docs"]:
            drops["event_too_large(>max_docs)"] += 1
            continue
        reps = rep.loc[rep_idx.loc[stories].values]
        if n_distinct_sources(reps.paper.tolist()) < ec["min_sources"]:
            drops["fewer_than_min_sources"] += 1
            continue
        kept.append((e, list(stories), reps.sort_values(["day", "row_id"])))
    st["events_dropped"] = dict(drops)
    # ---- fetch texts for kept clusters only (stream the parquet; memory-light)
    need_art = {int(x) for _, _, rs in kept for x in rs.row_id}
    story_rows = {}
    need_sum = set()
    mem_by_story = rep.groupby("story").members_exact.apply(lambda s: sorted(set(itertools.chain.from_iterable(s))))
    for _, stories, _ in kept:
        for s_ in stories:
            story_rows[s_] = mem_by_story.loc[s_]
            need_sum.update(story_rows[s_])
    art, summ = {}, {}
    pf = pq.ParquetFile(parquet)
    for batch in pf.iter_batches(batch_size=20000, columns=["row_id", "article_text", "human_summary"]):
        d = batch.to_pydict()
        for rid, a_, s_ in zip(d["row_id"], d["article_text"], d["human_summary"]):
            if rid in need_art:
                art[rid] = a_
            if rid in need_sum:
                summ[rid] = s_
    emb = Embedder("hashing")
    rows, d2 = [], Counter()
    for e, stories, reps in kept:
        docs = [clean_text(html.unescape(art[int(x)])) for x in reps.row_id]
        # story order must follow `reps` (chronological); map each rep row back to its story id
        sid_of_row = dict(zip(reps.row_id, reps.story))
        story_summaries = [[summ[x] for x in story_rows[sid_of_row[rid]]] for rid in reps.row_id]
        ref, chosen = build_silver_reference(story_summaries, emb, ec["silver_words"], ec["silver_min_words"],
                                             ec["silver_mmr_lambda"], ec["silver_redundancy_sim"], ec["min_summary_words"])
        if ref is None:
            d2["silver_reference_failed_or_too_short"] += 1
            continue
        first = reps.date.min()
        rows.append({
            "cluster_id": f"ns{int(reps.row_id.min()):06d}",
            "documents": docs, "summary": ref,
            "newspaper": [norm_paper(p) for p in reps.newspaper], "date": list(reps.date),
            "headline": [html.unescape(h) for h in reps.headline], "category": list(reps.category),
            "split_group": first[:7], "source_row_ids": [int(x) for x in reps.row_id],
            "member_summaries": [x for x in chosen if x],
        })
    st["events_dropped"].update(dict(d2))
    st["final_clusters"] = len(rows)
    if rows:
        nd_ = np.array([len(r_["documents"]) for r_ in rows])
        st["docs_per_cluster_histogram"] = {int(k_): int(v_) for k_, v_ in sorted(Counter(nd_).items())}
        st["distinct_sources_per_cluster_mean"] = float(np.mean([n_distinct_sources(r_["newspaper"]) for r_ in rows]))
        st["silver_reference_words"] = {q: float(np.percentile([len(r_["summary"].split()) for r_ in rows], p))
                                        for q, p in (("p10", 10), ("median", 50), ("p90", 90))}
        st["input_words_per_cluster"] = {q: float(np.percentile([sum(len(d.split()) for d in r_["documents"]) for r_ in rows], p))
                                         for q, p in (("p10", 10), ("median", 50), ("p90", 90))}
        st["date_range"] = [min(r_["date"][0] for r_ in rows), max(r_["date"][0] for r_ in rows)]
    st["config"] = ec
    os.makedirs(os.path.dirname(out_jsonl) or ".", exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r_ in rows:
            f.write(json.dumps(r_, ensure_ascii=False) + "\n")
    if report_path:
        json.dump(st, open(report_path, "w", encoding="utf-8"), indent=2)
    if audit_path and rows:                                           # manual-audit sample (rate these yourself!)
        rng = np.random.RandomState(ec.get("seed", 42))
        pick = rng.choice(len(rows), min(ec.get("audit_n", 50), len(rows)), replace=False)
        pd.DataFrame([{"cluster_id": rows[i]["cluster_id"], "n_docs": len(rows[i]["documents"]),
                       "newspapers": " | ".join(rows[i]["newspaper"]), "dates": " | ".join(rows[i]["date"]),
                       "headlines": " || ".join(rows[i]["headline"]), "silver_reference": rows[i]["summary"],
                       "same_event_yes_no": "", "reference_faithful_1to5": "", "notes": ""} for i in pick]
                     ).to_csv(audit_path, index=False)
    log.info(f"event clustering done: {len(rows)} clusters")
    return st
