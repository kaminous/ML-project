"""Offline unit tests (hashing embeddings + heuristic NLI; no model downloads, no GPU)."""
import numpy as np
import pytest

from agents.cross_document_aggregation import CrossDocumentAggregationAgent, align_entities
from agents.hamilton_packing import HamiltonPackingAgent
from evaluation.statistical_analysis import bootstrap_ci, holm, paired_compare
from reinforcement_learning.reward_function import RewardFunction
from tests.toy_data import TOY_DOCS
from utils.embeddings import Embedder
from utils.nli import NLIScorer
from utils.preprocessing import Sample, build_samples, make_splits, split_sentences, verify_no_leakage
from utils.text import extract_entities, get_numbers
import yaml

CFG = yaml.safe_load(open("configs/default.yaml"))
EMB = Embedder("hashing")
NLI = NLIScorer("heuristic")


def test_sentence_split_abbreviations():
    s = split_sentences("Dr. Rao met Mr. Sharma in New Delhi on Monday. The meeting lasted two hours today.")
    assert len(s) == 2 and s[0].startswith("Dr. Rao")


def test_numbers_and_entities():
    assert 400000.0 in get_numbers("compensation of Rs 4 lakh")
    assert 3000.0 in get_numbers("about 3,000 residents")
    assert "Anita Rao" in extract_entities("Collector Anita Rao ordered it, said Anita Rao.") or \
           "Collector Anita Rao" in extract_entities("Collector Anita Rao ordered it.")


def test_entity_alignment_does_not_merge_india_into_bank_of_india():
    m = align_entities([["narendra modi"], ["modi"], ["bank of india"], ["india"]])
    assert m["modi"] == "narendra modi" and m["india"] == "india"


def test_packing_budget_diversity():
    agent = HamiltonPackingAgent(EMB, dict(CFG["packing"], budget_tokens=60))
    out = agent.pack(TOY_DOCS)
    sel = out["selected"]
    assert sum(u.n_tokens for u in sel) <= 60
    assert len({u.doc_id for u in sel}) == 3          # every document represented
    assert all(0 <= u.score <= 1 for u in sel)


def test_redundancy_filter_reduces_near_duplicates():
    docs = [TOY_DOCS[0], TOY_DOCS[0].replace("12", "twelve"), TOY_DOCS[1]]
    on = HamiltonPackingAgent(EMB, dict(CFG["packing"], budget_tokens=200)).pack(docs)["selected"]
    off = HamiltonPackingAgent(EMB, dict(CFG["packing"], budget_tokens=200, use_redundancy_filter=False)).pack(docs)["selected"]
    assert len(on) <= len(off)


def test_aggregation_flags_numeric_conflict_and_keeps_both_claims():
    pk = HamiltonPackingAgent(EMB, dict(CFG["packing"], budget_tokens=400)).pack(TOY_DOCS)
    # The offline hashing embedder is purely lexical (sim of the two death-toll sentences ~0.19), so the
    # SBERT-calibrated candidate thresholds are lowered for this test only.
    low = dict(CFG["aggregation"], tau_conflict_candidate=0.15, tau_numeric=0.15)
    agg = CrossDocumentAggregationAgent(EMB, NLI, low)
    rep = agg.aggregate(pk["selected"], pk["embeddings"])
    assert any("12 people" in c.a_text + c.b_text for c in rep.conflicts)
    assert "[CONFLICT" in rep.text and "12 people" in rep.text and "15 people" in rep.text   # nothing silently dropped
    off = CrossDocumentAggregationAgent(EMB, NLI, dict(low, detect_contradictions=False))
    assert off.aggregate(pk["selected"], pk["embeddings"]).conflicts == []


def test_reward_components_in_range():
    rf = RewardFunction(EMB, NLI, CFG["reward"])
    units = [u for u in HamiltonPackingAgent(EMB, CFG["packing"]).pack(TOY_DOCS)["selected"]]
    good = "The flood in Riverton killed at least 12 people. Rescue teams evacuated residents from villages along the Sarda river."
    bad = "The flood flood flood flood flood flood. The flood flood flood flood flood flood."
    r = rf([good, bad], [[u.text for u in units]] * 2, [[u.score for u in units]] * 2, [None, None])
    for k in ("factuality", "coverage", "coherence", "relevance", "redundancy", "length"):
        assert 0 <= r[0][k] <= 1
    assert r[0]["total"] > r[1]["total"]
    assert r[1]["redundancy"] > r[0]["redundancy"]


def test_splits_have_no_leakage_even_with_shared_documents():
    base = "word " * 40
    mk = lambda cid, docs, ref: Sample(cid, docs, ref)
    ss = [mk(f"c{i}", [f"{base} unique{i} a", f"{base} unique{i} b"], f"reference summary number {i} " * 5) for i in range(40)]
    ss.append(mk("dup", ss[0].documents + ["another doc " * 20], "different reference " * 10))   # shares docs with c0
    sp = make_splits(ss, {"train": 0.6, "val": 0.2, "test": 0.2}, seed=1)
    verify_no_leakage(sp)
    where = {s.cluster_id: k for k, v in sp.items() for s in v}
    assert where["dup"] == where["c0"]
    assert sum(len(v) for v in sp.values()) == len(ss)


def test_statistics():
    rng = np.random.RandomState(0)
    a = rng.normal(0.5, 0.1, 60)
    b = a - 0.05 + rng.normal(0, 0.02, 60)
    m, lo, hi = bootstrap_ci(a, 2000)
    assert lo < m < hi
    r = paired_compare(a, b, 2000)
    assert r["mean_diff"] > 0 and r["p_wilcoxon"] < 0.001 and r["cohens_dz"] > 1
    assert holm([0.01, 0.04, 0.03])[0] == pytest.approx(0.03)



def test_article_rows_without_cluster_id_fail_instead_of_fabricating_clusters():
    import pandas as pd
    df = pd.DataFrame({
        "article_text": ["A sufficiently long article text " * 12, "Another sufficiently long article text " * 12],
        "summary": ["A human summary with enough words " * 6, "A different human summary with enough words " * 6],
    })
    with pytest.raises(ValueError, match="no multi-document cluster column"):
        build_samples(df, dict(CFG["data"], min_doc_words=5, min_summary_words=5))


def test_article_rows_with_multiple_reference_summaries_per_cluster_fail():
    import pandas as pd
    df = pd.DataFrame({
        "cluster_id": ["event-1", "event-1"],
        "article_text": ["First source article " * 20, "Second source article " * 20],
        "summary": ["First article reference summary " * 6, "Second article reference summary " * 6],
    })
    with pytest.raises(ValueError, match="distinct reference summaries"):
        build_samples(df, dict(CFG["data"], min_doc_words=5, min_summary_words=5))


def test_article_rows_group_only_with_verified_cluster_and_one_reference():
    import pandas as pd
    df = pd.DataFrame({
        "event_id": ["event-1", "event-1"],
        "article_text": ["First source article " * 20, "Second source article " * 20],
        "summary": ["Shared cluster-level reference summary " * 6] * 2,
    })
    samples, drops = build_samples(df, dict(CFG["data"], min_doc_words=5, min_summary_words=5))
    assert len(samples) == 1
    assert samples[0].cluster_id == "event-1"
    assert len(samples[0].documents) == 2


def test_document_fingerprint_uses_full_text_not_only_first_300_characters():
    from utils.preprocessing import doc_fingerprint
    prefix = "a" * 400
    assert doc_fingerprint(prefix + "x") != doc_fingerprint(prefix + "y")
    assert doc_fingerprint("Some   text!") == doc_fingerprint("some text")
