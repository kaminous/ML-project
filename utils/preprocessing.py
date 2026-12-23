"""Dataset loading, schema detection, inspection, cleaning and leak-free splitting.

NOTHING here assumes a particular NewsSumm file layout. `inspect_raw` reports what is actually
on disk; column names can be overridden in configs/default.yaml (data.*) if auto-detection is wrong.
"""
import ast
import hashlib
import json
import os
import re
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from utils.logging import get_logger

log = get_logger()
DATA_EXT = {".csv", ".tsv", ".json", ".jsonl", ".xlsx", ".xls", ".parquet"}


@dataclass
class Sample:
    cluster_id: str
    documents: list
    reference: str
    metadata: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


# ----------------------------------------------------------------------------- text
def clean_text(t):
    if t is None or (isinstance(t, float) and np.isnan(t)):
        return ""
    t = str(t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = t.replace("\u00a0", " ")
    t = re.sub(r"([a-z0-9][.!?])([A-Z])", r"\1 \2", t)   # NewsSumm has glued sentences: 'workers.Meanwhile' -> 'workers. Meanwhile'
    return re.sub(r"\s+", " ", t).strip()


_ABBR = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "no", "vs", "etc", "rs", "inc", "ltd", "co",
         "govt", "dept", "lt", "col", "gen", "capt", "sri", "smt", "shri", "a.m", "p.m", "i.e", "e.g",
         "u.s", "u.k", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
         "mt", "rd", "ave", "approx", "dist", "vol", "fig"}


def split_sentences(text, min_words=4):
    """Rule-based splitter (no NLTK download needed); guards common (Indian-English) abbreviations."""
    text = re.sub(r"\s+", " ", text or "").strip()
    parts, start = [], 0
    for m in re.finditer(r'([.!?]+)(["\')\]]*)\s+(?=["\'(\[]?[A-Z0-9])', text):
        end = m.end(2)
        chunk = text[start:end]
        last = chunk.rstrip(".!?\"')]").split(" ")[-1].lower().strip(".")
        if m.group(1) == "." and (last in _ABBR or (len(last) == 1 and last.isalpha())):
            continue
        parts.append(chunk.strip())
        start = m.end()
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return [p for p in parts if len(p.split()) >= min_words]


# ----------------------------------------------------------------------------- IO
def save_jsonl(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def load_jsonl(path, limit=None):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def load_split(cfg, split):
    rows = load_jsonl(os.path.join(cfg["paths"]["splits"], f"{split}.jsonl"))
    return [Sample(**r) for r in rows]


def find_data_files(raw_dir):
    for f in list(os.listdir(raw_dir)) if os.path.isdir(raw_dir) else []:
        if f.lower().endswith(".zip"):
            out = os.path.join(raw_dir, "_unzipped", os.path.splitext(f)[0])
            if not os.path.isdir(out):
                log.info(f"Extracting {f} -> {out}")
                with zipfile.ZipFile(os.path.join(raw_dir, f)) as z:
                    z.extractall(out)
    files, others = [], []
    for root, _, names in os.walk(raw_dir):
        if "__MACOSX" in root:
            continue
        for n in names:
            p = os.path.join(root, n)
            if os.path.splitext(n)[1].lower() in DATA_EXT:
                files.append(p)
            elif n != ".gitkeep" and not n.lower().endswith(".zip"):
                others.append(p)
    return sorted(files), sorted(others)


def read_table(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".csv", ".tsv"):
        sep = "\t" if ext == ".tsv" else ","
        err = None
        for enc in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                return pd.read_csv(path, sep=sep, encoding=enc, low_memory=False)
            except UnicodeDecodeError as e:
                err = e
        raise err
    if ext == ".jsonl":
        return pd.read_json(path, lines=True)
    if ext == ".json":
        with open(path, encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, dict):
            for v in obj.values():
                if isinstance(v, list) and v and isinstance(v[0], dict):
                    obj = v
                    break
        return pd.DataFrame(obj)
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if ext == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file type: {path}")


def load_raw_dataframe(cfg):
    ev = cfg["data"].get("event_clusters_file")
    if ev and os.path.exists(ev):
        log.info(f"Reading derived event-cluster file {ev} (see utils/event_clustering.py for the protocol)")
        df = pd.read_json(ev, lines=True)
        df["_source_file"] = os.path.basename(ev)
        return df, [ev]
    raw_dir = cfg["paths"]["raw"]
    files, _ = find_data_files(raw_dir)
    if cfg["data"].get("file"):
        files = [f for f in files if cfg["data"]["file"] in f]
    if not files:
        raise FileNotFoundError(
            f"No data files ({sorted(DATA_EXT)}) found under {raw_dir}. Download NewsSumm from its Zenodo "
            "record (linked from the MDPI paper) and put the files in data/raw/.")
    frames = []
    for f in files:
        log.info(f"Reading {f}")
        df = read_table(f)
        df["_source_file"] = os.path.relpath(f, raw_dir)
        frames.append(df)
    return pd.concat(frames, ignore_index=True), files


# ----------------------------------------------------------------------------- schema
def _find_col(columns, candidates, exclude=()):
    low = {str(c).lower().strip(): c for c in columns if c not in exclude}
    for cand in candidates:
        if cand in low:
            return low[cand]
    for cand in candidates:
        for l, c in low.items():
            if cand in l:
                return c
    return None


def detect_schema(df, dcfg):
    cols = [c for c in df.columns if c != "_source_file"]
    s = {}
    s["cluster_col"] = dcfg.get("cluster_col") or _find_col(
        cols, ["cluster_id", "cluster", "event_id", "story_id", "group_id", "topic_id", "set_id"])
    s["summary_col"] = dcfg.get("summary_col") or _find_col(cols, ["summary", "abstract", "highlights"])
    s["docs_col"] = dcfg.get("docs_col") or _find_col(cols, ["documents", "docs", "articles"],
                                                      exclude=[s["summary_col"]])
    excl = [x for x in (s["summary_col"], s["docs_col"], s["cluster_col"]) if x]
    s["doc_text_col"] = dcfg.get("doc_text_col") or (
        None if s["docs_col"] else _find_col(
            cols, ["article_text", "article", "text", "content", "body", "document"], exclude=excl))
    metas = [c for c in cols if str(c).lower().strip() in set(dcfg.get("meta_cols", []))]
    s["meta_cols"] = metas
    s["mode"] = "clustered_rows" if s["docs_col"] else ("article_rows" if s["doc_text_col"] else None)
    return s


def parse_docs(value, sep):
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean_text(v) for v in value]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    s = str(value).strip()
    if s.startswith("["):
        for parser in (json.loads, ast.literal_eval):
            try:
                obj = parser(s)
                if isinstance(obj, list):
                    return [clean_text(v) for v in obj]
            except Exception:
                pass
    if sep and sep in s:
        return [clean_text(p) for p in s.split(sep)]
    return [clean_text(s)]


def build_samples(df, dcfg):
    """Convert the raw table to Sample objects. Returns (samples, drop_report)."""
    sch = detect_schema(df, dcfg)
    if sch["summary_col"] is None or sch["mode"] is None:
        raise ValueError(
            "Could not detect the schema. Columns found: %s\nSet data.summary_col and data.doc_text_col "
            "(or data.docs_col) [and optionally data.cluster_col] in configs/default.yaml." % list(df.columns))
    drops = Counter()
    raw = []  # (cluster_id, docs, summary, meta)
    if sch["mode"] == "clustered_rows":
        for i, row in df.iterrows():
            cid = str(row[sch["cluster_col"]]) if sch["cluster_col"] else f"row{i}"
            raw.append((cid, parse_docs(row[sch["docs_col"]], dcfg.get("docs_separator")),
                        clean_text(row[sch["summary_col"]]),
                        {c: (list(row[c]) if isinstance(row[c], (list, np.ndarray)) else str(row[c]))
                         for c in sch["meta_cols"]}))
    else:
        key = sch["cluster_col"]
        if key is None:
            raise ValueError(
                "The detected dataset is article-level (one article text and one reference summary per row), "
                "but no multi-document cluster column was found. Do NOT group articles by identical summaries: "
                "that does not create valid event clusters and can silently produce single-document or "
                "mislabelled examples. Supply a verified cluster column with data.cluster_col, or provide a "
                "pre-clustered file containing a documents column and one cluster-level reference summary. "
                "If the downloaded NewsSumm schema has no event/cluster IDs, a defensible clustering and "
                "cluster-reference construction protocol must be established before MDS training/evaluation."
            )
        for cid, g in df.groupby(key, sort=False, dropna=False):
            sums = list(dict.fromkeys(clean_text(x) for x in g[sch["summary_col"]] if clean_text(x)))
            if len(sums) > 1:
                raise ValueError(
                    f"Cluster {cid!r} contains {len(sums)} distinct reference summaries. "
                    "A multi-document cluster needs one explicitly defined cluster-level reference; "
                    "the pipeline will not silently choose the first article summary. Prepare a cluster-level "
                    "reference column/file or define and document a reference aggregation protocol."
                )
            meta = {c: [str(x) for x in g[c].tolist()] for c in sch["meta_cols"]}
            raw.append((str(cid), [clean_text(x) for x in g[sch["doc_text_col"]]],
                        sums[0] if sums else "", meta))
    samples = []
    for cid, docs, summ, meta in raw:
        n0 = len(docs)
        seen, kept = set(), []
        for d in docs:
            fp = doc_fingerprint(d)
            if not d or len(d.split()) < dcfg.get("min_doc_words", 30):
                drops["docs_too_short_or_empty"] += 1
            elif fp in seen:
                drops["duplicate_docs_within_cluster"] += 1
            else:
                seen.add(fp)
                kept.append(d)
        if len(kept) > dcfg.get("max_docs", 10):
            drops["clusters_truncated_to_max_docs"] += 1
            kept = kept[: dcfg["max_docs"]]
        if len(summ.split()) < dcfg.get("min_summary_words", 20):
            drops["clusters_dropped_short_or_missing_summary"] += 1
            continue
        if len(kept) < dcfg.get("min_docs", 2):
            drops["clusters_dropped_too_few_docs"] += 1
            continue
        samples.append(Sample(cid, kept, summ, meta))
    if dcfg.get("max_samples"):
        samples = samples[: dcfg["max_samples"]]
    return samples, dict(drops)


# ----------------------------------------------------------------------------- inspection
def _describe(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return {}
    return {"n": int(x.size), "min": float(x.min()), "mean": float(x.mean()), "median": float(np.median(x)),
            "p90": float(np.percentile(x, 90)), "p95": float(np.percentile(x, 95)), "max": float(x.max())}


def inspect_raw(cfg):
    """Report what is ACTUALLY in the dataset files (no assumed statistics)."""
    df, files = load_raw_dataframe(cfg)
    _, others = find_data_files(cfg["paths"]["raw"])
    sch = detect_schema(df, cfg["data"])
    rep = {"files": files, "non_data_files(check for LICENSE/README)": others,
           "n_rows": int(len(df)), "columns": [str(c) for c in df.columns],
           "missing_or_empty_per_column": {str(c): int(df[c].isna().sum() + (df[c].astype(str).str.strip() == "").sum())
                                           for c in df.columns},
           "detected_schema": sch}
    try:
        rep["fully_duplicated_rows"] = int(df.drop(columns=["_source_file"]).duplicated().sum())
    except Exception as e:
        rep["fully_duplicated_rows"] = f"n/a ({e})"
    if sch.get("doc_text_col"):
        rep["duplicate_article_texts"] = int(df[sch["doc_text_col"]].astype(str).duplicated().sum())
        rep["article_length_words"] = _describe(df[sch["doc_text_col"]].astype(str).str.split().str.len())
    if sch.get("summary_col"):
        rep["summary_length_words(row-level)"] = _describe(df[sch["summary_col"]].astype(str).str.split().str.len())
    try:
        samples, drops = build_samples(df, cfg["data"])
        rep["after_cleaning"] = {
            "n_clusters": len(samples), "drops": drops,
            "docs_per_cluster": _describe([len(s.documents) for s in samples]),
            "docs_per_cluster_histogram": dict(sorted(Counter(len(s.documents) for s in samples).items())),
            "doc_length_words": _describe([len(d.split()) for s in samples for d in s.documents]),
            "summary_length_words": _describe([len(s.reference.split()) for s in samples]),
            "total_input_words_per_cluster": _describe([sum(len(d.split()) for d in s.documents) for s in samples]),
            "duplicate_reference_summaries_across_clusters": len(samples) - len({s.reference for s in samples}),
        }
        if samples:
            rep["preview"] = {"cluster_id": samples[0].cluster_id,
                              "doc0_start": samples[0].documents[0][:300], "reference_start": samples[0].reference[:300]}
    except Exception as e:
        rep["build_samples_error"] = str(e)
    return rep


# ----------------------------------------------------------------------------- splits
def doc_fingerprint(text):
    """Stable fingerprint of full normalized text (exact duplicate detection, not fuzzy matching)."""
    t = re.sub(r"\W+", " ", clean_text(text).casefold(), flags=re.UNICODE).strip()
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def make_splits(samples, ratios, seed=42):
    """Leak-free splits. Clusters that share ANY document, the same reference summary, or the same
    metadata['split_group'] (calendar month for derived NewsSumm clusters) are merged into one component, and whole components are assigned to a single split."""
    n = len(samples)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    owner = {}
    for i, s in enumerate(samples):
        keys = [("d", doc_fingerprint(d)) for d in s.documents] + [("s", doc_fingerprint(s.reference))]
        if s.metadata.get("split_group"):          # e.g. calendar month: ongoing events stay in one split
            keys.append(("g", str(s.metadata["split_group"])))
        for k in keys:
            if k in owner:
                parent[find(i)] = find(owner[k])
            else:
                owner[k] = i
    comps = defaultdict(list)
    for i in range(n):
        comps[find(i)].append(i)
    comp_list = list(comps.values())
    rng = np.random.RandomState(seed)
    rng.shuffle(comp_list)
    names = list(ratios)
    targets = {k: ratios[k] * n for k in names}
    splits = {k: [] for k in names}
    for comp in comp_list:
        # assign to the split furthest below its target fraction
        k = max(names, key=lambda k: targets[k] - len(splits[k]))
        splits[k].extend(samples[i] for i in comp)
    verify_no_leakage(splits)
    return splits


def verify_no_leakage(splits):
    seen_docs, seen_sums = {}, {}
    for name, ss in splits.items():
        for s in ss:
            for d in s.documents:
                fp = doc_fingerprint(d)
                if fp in seen_docs and seen_docs[fp] != name:
                    raise AssertionError(f"Document leak between {seen_docs[fp]} and {name}")
                seen_docs[fp] = name
            fp = doc_fingerprint(s.reference)
            if fp in seen_sums and seen_sums[fp] != name:
                raise AssertionError(f"Reference-summary leak between {seen_sums[fp]} and {name}")
            seen_sums[fp] = name
    return True


