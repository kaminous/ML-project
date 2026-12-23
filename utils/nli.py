"""NLI scorer: returns probabilities [contradiction, entailment, neutral] per (premise, hypothesis)."""
import re

import numpy as np

_NEG = {"not", "no", "never", "denied", "denies", "deny", "none", "neither", "without", "refused"}
_STOP = set("a an the of in on at to for and or is are was were be been by with as from that this it its has "
            "have had will would said says".split())


def _toks(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def _nums(s):
    return set(re.findall(r"\d+(?:\.\d+)?", s.replace(",", "")))


class NLIScorer:
    def __init__(self, backend="hf", model="cross-encoder/nli-deberta-v3-small", batch_size=32,
                 max_length=320, device=None):
        self.backend, self.batch_size, self.max_length = backend, batch_size, max_length
        if backend == "hf":
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self.torch = torch
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.tok = AutoTokenizer.from_pretrained(model)
            self.model = AutoModelForSequenceClassification.from_pretrained(model).to(self.device).eval()
            if self.device == "cuda":
                self.model.half()
            id2 = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
            find = lambda p: [i for i, l in id2.items() if l.startswith(p)][0]
            self.idx = [find("contra"), find("entail"), find("neutral")]
        elif backend != "heuristic":
            raise ValueError(backend)

    def probs(self, premises, hypotheses):
        assert len(premises) == len(hypotheses)
        if not premises:
            return np.zeros((0, 3), dtype=np.float32)
        if self.backend == "heuristic":
            return self._heuristic(premises, hypotheses)
        out = []
        t = self.torch
        for i in range(0, len(premises), self.batch_size):
            enc = self.tok(premises[i:i + self.batch_size], hypotheses[i:i + self.batch_size], truncation=True,
                           max_length=self.max_length, padding=True, return_tensors="pt").to(self.device)
            with t.no_grad():
                p = t.softmax(self.model(**enc).logits.float(), dim=-1)[:, self.idx]
            out.append(p.cpu().numpy())
        return np.concatenate(out)

    @staticmethod
    def _heuristic(premises, hypotheses):
        res = []
        for p, h in zip(premises, hypotheses):
            ht = {w for w in _toks(h) if w not in _STOP}
            pt = set(_toks(p))
            ov = len(ht & pt) / max(1, len(ht))
            neg = bool(_NEG & pt) != bool(_NEG & set(_toks(h)))
            npn, nhn = _nums(p), _nums(h)
            numm = bool(npn) and bool(nhn) and not (nhn <= npn)
            con = 0.8 if (ov >= 0.5 and (neg or numm)) else 0.0
            ent = ov * (1 - con)
            res.append([con, ent, max(0.0, 1 - con - ent)])
        return np.asarray(res, dtype=np.float32)
