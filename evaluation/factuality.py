"""Factual-consistency / hallucination metrics.

IMPLEMENTED (automatic, proxy for human judgement):
  * nli_support            : mean over summary sentences of max entailment vs top-k source sentences (SummaC-ZS style)
  * unsupported_sentence_rate / any_unsupported (hallucination frequency at sentence / summary level)
  * contradicted_sentence_rate
  * entity_hallucination_rate / number_hallucination_rate : entities / numbers in the summary absent from the sources
  * FactCC (optional, evaluation.factcc.enabled; checkpoint id must be verified by you)
NOT IMPLEMENTED: QAGS and QAFactEval. They need separate QG/QA model stacks; use `export_for_external` and run
the official implementations on the exported file. Do NOT report them unless you actually ran them.
Automatic scores are NOT manually verified factuality: do a human audit of a sample (see README).
"""
import json

import numpy as np

from utils.preprocessing import split_sentences
from utils.text import extract_entities, get_numbers, norm_for_match, normalize_entity


class FactualityEvaluator:
    def __init__(self, embedder, nli, top_k=3, support_threshold=0.5, factcc=None):
        self.emb, self.nli, self.k, self.thr, self.factcc = embedder, nli, top_k, support_threshold, factcc

    def prepare_source(self, documents):
        sents, doc_ids = [], []
        for d, doc in enumerate(documents):
            for s in split_sentences(doc, 4):
                sents.append(s)
                doc_ids.append(d)
        E = self.emb.encode(sents)
        text = norm_for_match(" ".join(documents))
        return {"sents": sents, "doc_ids": doc_ids, "embs": E, "norm_text": text,
                "token_set": set(text.split()), "numbers": set().union(*[get_numbers(d) for d in documents])}

    def score(self, summary, src):
        sents = split_sentences(summary, 3) or ([summary] if summary.strip() else [])
        if not sents or not src["sents"]:
            return {"nli_support": 0.0, "unsupported_sentence_rate": 1.0, "any_unsupported": 1.0,
                    "contradicted_sentence_rate": 0.0, "entity_hallucination_rate": 0.0,
                    "number_hallucination_rate": 0.0}
        sim = self.emb.encode(sents) @ src["embs"].T
        k = min(self.k, len(src["sents"]))
        prem, hyp, own = [], [], []
        for i, s in enumerate(sents):
            for j in np.argsort(-sim[i])[:k]:
                prem.append(src["sents"][j])
                hyp.append(s)
                own.append(i)
        p = self.nli.probs(prem, hyp)
        own = np.array(own)
        ent = np.array([p[own == i, 1].max() for i in range(len(sents))])
        con = np.array([p[own == i, 0].max() for i in range(len(sents))])
        out = {"nli_support": float(ent.mean()), "unsupported_sentence_rate": float((ent < self.thr).mean()),
               "any_unsupported": float((ent < self.thr).any()), "contradicted_sentence_rate": float((con >= 0.5).mean())}
        ents = [e for e in {normalize_entity(x) for x in extract_entities(summary)} if e]
        bad = [e for e in ents if e not in src["norm_text"] and not all(t in src["token_set"] for t in e.split())]
        out["entity_hallucination_rate"] = len(bad) / len(ents) if ents else 0.0
        nums = get_numbers(summary)
        out["number_hallucination_rate"] = len([n for n in nums if n not in src["numbers"]]) / len(nums) if nums else 0.0
        if self.factcc is not None:
            out["factcc_correct"] = self.factcc.score(sents, [src["sents"][j] for j in sim.argmax(1)])
        return out


class FactCCScorer:
    """Optional. Verify the checkpoint id/labels yourself; the label whose name contains 'correct' (not 'incorrect') is used."""

    def __init__(self, model="manueldeprada/FactCC", device=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.t = torch
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSequenceClassification.from_pretrained(model).to(self.dev).eval()
        id2 = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        self.ok = [i for i, l in id2.items() if "correct" in l and "incorrect" not in l][0]

    def score(self, claims, contexts):
        enc = self.tok(contexts, claims, truncation=True, max_length=512, padding=True, return_tensors="pt").to(self.dev)
        with self.t.no_grad():
            pr = self.t.softmax(self.model(**enc).logits, -1)[:, self.ok]
        return float(pr.mean())


def export_for_external(preds, samples_by_id, path):
    """Write source/summary pairs for running the official QAGS / QAFactEval implementations."""
    with open(path, "w", encoding="utf-8") as f:
        for p in preds:
            s = samples_by_id[p["cluster_id"]]
            f.write(json.dumps({"id": p["cluster_id"], "source": "\n\n".join(s.documents),
                                "summary": p["prediction"]}, ensure_ascii=False) + "\n")
