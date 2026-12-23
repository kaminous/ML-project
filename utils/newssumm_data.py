"""Streaming loader for the NewsSumm xlsx (348k rows; pandas.read_excel would need many GB and minutes).

The Zenodo xlsx has 123 columns of which only the first six are populated:
newspaper_name, published_date, headline, article_text, human_summary, news_category.
`convert_xlsx` streams those six into a Parquet file (row groups of `chunk` rows) and adds helper columns:
row_id, date (ISO or ''), art_hash (SHA-256 of normalised full article text), lead (first 80 words), word counts.
"""
import hashlib
import re

import pandas as pd

from utils.logging import get_logger

log = get_logger()
COLS = ["newspaper", "published_date", "headline", "article_text", "human_summary", "category"]


def norm_hash(text):
    t = re.sub(r"\W+", " ", str(text).casefold(), flags=re.UNICODE).strip()
    return hashlib.sha256(t.encode("utf-8")).hexdigest()[:32]


def _finish(rows, start_id):
    import pandas as pd
    df = pd.DataFrame(rows, columns=COLS)
    for c in COLS:
        df[c] = df[c].map(lambda x: "" if x is None else str(x).strip())
    d = pd.to_datetime(df["published_date"], errors="coerce")
    df["date"] = d.dt.strftime("%Y-%m-%d").fillna("")
    df["row_id"] = range(start_id, start_id + len(df))
    df["art_hash"] = df["article_text"].map(norm_hash)
    df["lead"] = df["article_text"].map(lambda t: " ".join(t.split()[:80]))
    df["n_words_article"] = df["article_text"].str.split().str.len()
    df["n_words_summary"] = df["human_summary"].str.split().str.len()
    return df.drop(columns=["published_date"])


def convert_xlsx(xlsx_path, out_parquet, chunk=20000):
    import openpyxl
    import pyarrow as pa
    import pyarrow.parquet as pq
    wb = openpyxl.load_workbook(xlsx_path, read_only=True)
    ws = wb.worksheets[0]
    writer, rows, n, header = None, [], 0, None
    for i, r in enumerate(ws.iter_rows(min_col=1, max_col=6, values_only=True)):
        if i == 0:
            header = [str(c).strip() if c else "" for c in r]
            log.info(f"xlsx header (first 6 cols): {header}")
            continue
        rows.append(r)
        if len(rows) >= chunk:
            df = _finish(rows, n)
            tbl = pa.Table.from_pandas(df, preserve_index=False)
            writer = writer or pq.ParquetWriter(out_parquet, tbl.schema)
            writer.write_table(tbl)
            n += len(rows)
            rows = []
            log.info(f"  converted {n} rows")
    if rows:
        df = _finish(rows, n)
        tbl = pa.Table.from_pandas(df, preserve_index=False)
        writer = writer or pq.ParquetWriter(out_parquet, tbl.schema)
        writer.write_table(tbl)
        n += len(rows)
    writer.close()
    log.info(f"wrote {n} rows -> {out_parquet}")
    return n


def profile_raw(parquet_path):
    """Reproducible profile of the converted raw file (what is actually in NewsSumm). No assumptions."""
    import hashlib
    import numpy as np
    df = pd.read_parquet(parquet_path, columns=["art_hash", "human_summary", "date", "newspaper", "category",
                                                "n_words_article", "n_words_summary", "headline"])
    n = len(df)
    q = lambda a: {k: float(np.percentile(a, v)) for k, v in {"p1": 1, "p10": 10, "median": 50, "p90": 90, "p99": 99}.items()}
    df["sum_hash"] = df.human_summary.map(lambda s: hashlib.sha1(s.encode()).hexdigest()[:16])
    g = df.groupby("art_hash").agg(n=("sum_hash", "size"), ns=("sum_hash", "nunique"))
    dup = g[g.n > 1]
    dated = df.date[df.date != ""]
    return {
        "rows": n, "columns_populated": ["newspaper", "published_date", "headline", "article_text", "human_summary", "category"],
        "has_cluster_or_event_id": False,
        "empty_values": {c: int((df[c] == "").sum()) for c in ("newspaper", "date", "headline", "human_summary", "category")},
        "distinct_newspaper_strings": int(df.newspaper.nunique()), "distinct_category_strings": int(df.category.nunique()),
        "categories_with_>=100_rows": int((df.category.value_counts() >= 100).sum()),
        "article_words": q(df.n_words_article.values), "summary_words": q(df.n_words_summary.values),
        "articles_<30_words": int((df.n_words_article < 30).sum()), "summaries_<20_words": int((df.n_words_summary < 20).sum()),
        "unique_article_texts(exact)": int(len(g)), "rows_that_are_exact_duplicate_articles": int(n - len(g)),
        "max_copies_of_one_article": int(g.n.max()),
        "duplicate_article_groups": int(len(dup)),
        "dup_groups_with_identical_summaries_pct": float(100 * (dup.ns == 1).mean()) if len(dup) else None,
        "dup_groups_with_>=2_distinct_summaries": int((dup.ns >= 2).sum()),
        "unparseable_or_missing_dates": int((df.date == "").sum()),
        "dates_in_1998-2025": int(((dated >= "1998-01-01") & (dated <= "2025-12-31")).sum()),
        "dates_outside_1998-2025(suspect)": int(((dated < "1998-01-01") | (dated > "2025-12-31")).sum()),
    }
