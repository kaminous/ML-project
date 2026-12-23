"""Agent 3 - Faithful Generator Agent: encoder-decoder (BART by default) + post-hoc support verification.

Training: experiments/sft.py (supervised) then reinforcement_learning/scst_trainer.py (RL).
`verify` gives sentence-level traceability: each generated sentence is linked to its best-supporting
source sentence (doc id + sentence id) and an NLI entailment score.
"""
import numpy as np

from utils.preprocessing import split_sentences


class FaithfulGeneratorAgent:
    def __init__(self, checkpoint, gen_cfg, device=None, input_prefix=""):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        from utils.config import infer_dtype
        self.torch = torch
        self.cfg, self.prefix = gen_cfg, input_prefix
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(checkpoint)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint, torch_dtype=infer_dtype(self.device))
        self.model.to(self.device).eval()

    def generate(self, texts):
        c, torch = self.cfg, self.torch
        outs = []
        bs = c.get("batch_size", 2)
        for i in range(0, len(texts), bs):
            batch = [self.prefix + t for t in texts[i:i + bs]]
            enc = self.tok(batch, max_length=c["max_input_tokens"], truncation=True, padding=True,
                           return_tensors="pt").to(self.device)
            with torch.no_grad():
                ids = self.model.generate(
                    **enc, num_beams=c.get("num_beams", 4), no_repeat_ngram_size=c.get("no_repeat_ngram_size", 3),
                    max_new_tokens=c.get("max_new_tokens", 256), min_new_tokens=c.get("min_new_tokens", 50),
                    length_penalty=c.get("length_penalty", 1.0), early_stopping=True)
            outs += self.tok.batch_decode(ids, skip_special_tokens=True)
        return [o.strip() for o in outs]

    def verify(self, summary, source_units, embedder, nli):
        """Trace each summary sentence to source sentences.
        Returns a list of dicts: sentence, best_doc (1-based), best_sent, entail, contradict, supported."""
        v = self.cfg.get("verify", {})
        sents = split_sentences(summary, min_words=3) or ([summary] if summary.strip() else [])
        if not sents or not source_units:
            return []
        U = embedder.encode([u.text for u in source_units])
        Sm = embedder.encode(sents)
        sim = Sm @ U.T
        k = min(v.get("top_k", 3), len(source_units))
        pairs, owner = [], []
        for si, s in enumerate(sents):
            for ui in np.argsort(-sim[si])[:k]:
                pairs.append((source_units[ui].text, s))
                owner.append((si, int(ui)))
        p = nli.probs([a for a, _ in pairs], [b for _, b in pairs])
        rows = []
        for si, s in enumerate(sents):
            idx = [j for j, (a, _) in enumerate(owner) if a == si]
            best = max(idx, key=lambda j: p[j, 1])
            u = source_units[owner[best][1]]
            ent = float(p[best, 1])
            rows.append({"sentence": s, "best_doc": u.doc_id + 1, "best_sent": u.sent_id, "entail": ent,
                         "contradict": float(max(p[j, 0] for j in idx)),
                         "supported": ent >= v.get("support_threshold", 0.5)})
        return rows
