"""Offline tests of the NewsSumm event-clustering protocol on a SYNTHETIC table (not real data)."""
import json
import random

import pandas as pd
import yaml

from utils.event_clustering import build_event_clusters, n_distinct_sources, norm_paper
from utils.newssumm_data import norm_hash
from utils.preprocessing import Sample, clean_text, make_splits, verify_no_leakage

CFG = yaml.safe_load(open("configs/default.yaml"))
CFG["event_clustering"]["min_article_words"] = 20
CFG["event_clustering"]["min_terms"] = 3      # synthetic articles are tiny


def _row(i, paper, date, headline, text, summ):
    return {"row_id": i, "newspaper": paper, "date": date, "headline": headline, "article_text": text,
            "human_summary": summ, "category": "National", "art_hash": norm_hash(text),
            "lead": " ".join(text.split()[:80]), "n_words_article": len(text.split()), "n_words_summary": len(summ.split())}


def _filler(i, rng):
    w = lambda k: " ".join(f"zq{i}x{rng.randint(0, 9999)}w{j}" for j in range(k))
    return _row(1000 + i, f"paper{i % 7}", f"2024-0{1 + i % 6}-{10 + i % 15}", w(5), w(40) + ".",
                "Short unrelated summary words here today. " + w(15) + ".")


def _words(pool, rng, k):
    return " ".join(rng.sample(pool, k))


def _table():
    rng = random.Random(7)
    agni = [f"agniterm{j}" for j in range(24)]
    gyan = [f"gyanterm{j}" for j in range(24)]
    summ = lambda a, b: f"{a} was reported on Monday by officials in the capital today. {b} was widely discussed by analysts afterwards."
    base = _words(agni, rng, 14)
    rows = [
        _row(1, "The Hindu", "2024-03-11", "Agni test one", (_words(agni, rng, 14) + " ") * 2, summ("India tested the Agni missile with MIRV technology", "The DRDO called the launch from Odisha a success")),
        _row(2, "Asian Age", "2024-03-12", "Agni test two", (_words(agni, rng, 14) + " ") * 2, summ("The Agni test with multiple warheads succeeded off the Odisha coast", "Scientists monitored the trajectory carefully")),
        _row(3, "Mint", "2024-03-11", "Missile launch", (_words(agni, rng, 14) + " ") * 2, summ("A long range missile was fired from Wheeler island", "Analysts said the launch strengthens deterrence")),
        # same-paper-only event -> dropped by min_sources
        _row(5, "Tribune", "2024-02-02", "Gyan one", (_words(gyan, rng, 14) + " ") * 2, summ("The ASI submitted the survey report to the Varanasi court", "Both sides reacted cautiously")),
        _row(6, "Tribune", "2024-02-03", "Gyan two", (_words(gyan, rng, 14) + " ") * 2, summ("The survey report reached the Varanasi court on Friday", "Lawyers said the findings remain sealed")),
        _row(8, "Tribune", "2024-02-02", "Gyan three", (_words(gyan, rng, 14) + " ") * 2, summ("The court received the ASI report in a sealed cover", "The next hearing will follow shortly")),
        # same vocabulary as the Agni event but 25 days later -> outside the window
        _row(7, "Mint", "2024-04-05", "Agni again", (_words(agni, rng, 14) + " ") * 2, summ("Another launch happened weeks later", "Observers noted continuing trials")),
    ]
    near = dict(rows[0]); near.update(row_id=4, newspaper="THE HINDU", article_text=rows[0]["article_text"].strip() + " extra",
                                       headline="Agni test one")      # near-duplicate re-entry of row 1
    near["art_hash"] = norm_hash(near["article_text"]); near["lead"] = " ".join(near["article_text"].split()[:80])
    near["n_words_article"] = len(near["article_text"].split())
    rows.append(near)
    rows += [_filler(i, rng) for i in range(200)]
    return pd.DataFrame(rows)


def test_protocol_on_synthetic_table(tmp_path):
    pq = tmp_path / "ns.parquet"
    _table().to_parquet(pq)
    out = tmp_path / "clusters.jsonl"
    st = build_event_clusters(CFG, str(pq), str(out), str(tmp_path / "r.json"), str(tmp_path / "audit.csv"))
    rows = [json.loads(l) for l in open(out)]
    assert st["final_clusters"] == 1 and len(rows) == 1
    r = rows[0]
    assert len(r["documents"]) == 3                       # 4 articles, 1 near-duplicate collapsed
    assert n_distinct_sources(r["newspaper"]) >= 2
    assert st["events_dropped"].get("fewer_than_min_sources", 0) >= 1   # Tribune-only event removed
    assert all(d != "2024-04-05" for d in r["date"])   # late article not linked      # 20-day-later article not linked
    assert len(r["summary"].split()) >= CFG["event_clustering"]["silver_min_words"]
    assert r["split_group"] == "2024-03" and len(r["member_summaries"]) == 3


def test_source_name_normalisation():
    assert norm_paper("The Times of India") == "times of india"
    assert n_distinct_sources(["hindu", "hindus", "hindustan time", "hindustan times"]) == 2
    assert n_distinct_sources(["indian express", "new indian express"]) == 2


def test_clean_text_splits_glued_sentences():
    assert clean_text("200 workers.Meanwhile, Lee said") == "200 workers. Meanwhile, Lee said"


def test_month_block_splits_keep_groups_together():
    mk = lambda i, g: Sample(f"c{i}", [f"unique document number {i} " * 12, f"another doc {i} " * 12], f"reference {i} " * 10,
                             {"split_group": g})
    ss = [mk(i, f"2024-{1 + i % 12:02d}") for i in range(120)]
    sp = make_splits(ss, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=3)
    verify_no_leakage(sp)
    groups = {k: {s.metadata["split_group"] for s in v} for k, v in sp.items()}
    assert not (groups["train"] & groups["test"]) and not (groups["train"] & groups["val"])
