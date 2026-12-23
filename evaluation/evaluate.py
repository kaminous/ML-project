"""Evaluation orchestrator: predictions JSONL -> per-sample metrics table (same protocol for every system)."""
import os

import pandas as pd

from evaluation.coverage import reference_coverage, source_doc_coverage
from evaluation.factuality import FactCCScorer, FactualityEvaluator
from evaluation.redundancy import redundancy_metrics
from evaluation.rouge import rouge_per_sample
from utils.embeddings import Embedder
from utils.logging import get_logger
from utils.nli import NLIScorer
from utils.preprocessing import load_jsonl

log = get_logger()


class Evaluator:
    def __init__(self, cfg, embedder=None, nli=None, use_bertscore=True):
        e = cfg["evaluation"]
        self.cfg = cfg
        self.emb = embedder or Embedder("sbert", e["embedder"])
        self.nli = nli or NLIScorer("hf", e["nli_model"], e.get("nli_batch_size", 16))
        factcc = FactCCScorer(e["factcc"]["model"]) if e.get("factcc", {}).get("enabled") else None
        self.fact = FactualityEvaluator(self.emb, self.nli, e["top_k_premises"], e["support_threshold"], factcc)
        self.bert = None
        if use_bertscore:
            from evaluation.bertscore import BERTScoreEvaluator
            self.bert = BERTScoreEvaluator(e["bertscore_model"], e["bertscore_batch_size"])
        self._src = {}

    def evaluate(self, system, preds, samples_by_id):
        e = self.cfg["evaluation"]
        refs = [samples_by_id[p["cluster_id"]].reference for p in preds]
        texts = [p["prediction"] for p in preds]
        rows = rouge_per_sample(texts, refs)
        # multi-reference view (derived NewsSumm clusters): the same summary scored against each MEMBER article's own
        # human summary. Reported next to, not instead of, the silver cluster reference.
        for r, p, cid in zip(rows, texts, [q["cluster_id"] for q in preds]):
            ms = samples_by_id[cid].metadata.get("member_summaries")
            if isinstance(ms, list) and ms:
                sc = [x["rougeL"] for x in rouge_per_sample([p] * len(ms), ms)]
                r["rougeL_member_mean"], r["rougeL_member_max"] = sum(sc) / len(sc), max(sc)
        if self.bert:
            for r, b in zip(rows, self.bert.score(texts, refs)):
                r.update(b)
        for i, p in enumerate(preds):
            s = samples_by_id[p["cluster_id"]]
            if p["cluster_id"] not in self._src:
                self._src[p["cluster_id"]] = self.fact.prepare_source(s.documents)
            src = self._src[p["cluster_id"]]
            rows[i].update(self.fact.score(p["prediction"], src))
            rows[i].update(reference_coverage(p["prediction"], s.reference, self.emb, e["coverage_tau"]))
            rows[i].update(source_doc_coverage(p["prediction"], src["embs"], src["doc_ids"], self.emb))
            rows[i].update(redundancy_metrics(p["prediction"], self.emb, e["redundancy_tau"]))
            rows[i].update({"system": system, "cluster_id": p["cluster_id"], "time_s": p.get("time_s"),
                            "peak_gpu_mb": p.get("peak_gpu_mb"), "ref_words": len(s.reference.split())})
            if p.get("extra", {}).get("conflicts") is not None:
                rows[i]["n_conflicts_flagged"] = len(p["extra"]["conflicts"])
        df = pd.DataFrame(rows)
        out = os.path.join(self.cfg["paths"]["outputs"], "metrics", f"{system.replace('@', '_')}_per_sample.csv")
        df.to_csv(out, index=False)
        log.info(f"[eval] {system}: {len(df)} samples -> {out}")
        return df


METRICS = ["rouge1", "rouge2", "rougeL", "rougeL_member_mean", "rougeL_member_max", "bertscore_f1", "nli_support", "unsupported_sentence_rate",
           "any_unsupported", "contradicted_sentence_rate", "entity_hallucination_rate",
           "number_hallucination_rate", "coverage_soft", "coverage_hard", "source_doc_coverage",
           "redundancy_pairs", "trigram_repeat", "coherence_adjacent_sim", "n_words"]


def load_predictions(cfg, system):
    path = os.path.join(cfg["paths"]["outputs"], "predictions", f"{system.replace('@', '_')}.jsonl")
    return load_jsonl(path)
