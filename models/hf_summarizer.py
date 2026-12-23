"""Common inference interface for all baselines (identical decoding settings -> fair comparison)."""
import torch

from utils.config import get_device, infer_dtype


def water_fill(lengths, budget):
    """Split a token budget across documents: short docs keep everything, the rest is shared equally."""
    n = len(lengths)
    alloc, remaining, left = [0] * n, max(budget, 0), n
    for i in sorted(range(n), key=lambda i: lengths[i]):
        a = min(lengths[i], remaining // left)
        alloc[i] = a
        remaining -= a
        left -= 1
    return alloc


def build_multidoc_ids(documents, tok, max_len, prefix="", sep_text="\n"):
    """Concatenate documents with an equal per-document token share (no document is silently dropped)."""
    pre = tok.encode(prefix, add_special_tokens=False) if prefix else []
    sep = tok.encode(sep_text, add_special_tokens=False) if sep_text else []
    n_special = len(tok.build_inputs_with_special_tokens([]))
    docs = [tok.encode(d, add_special_tokens=False, truncation=False) for d in documents]
    budget = max_len - n_special - len(pre) - len(sep) * (len(docs) - 1)
    alloc = water_fill([len(d) for d in docs], budget)
    ids = list(pre)
    for i, (d, a) in enumerate(zip(docs, alloc)):
        ids += d[:a]
        if i < len(docs) - 1:
            ids += sep
    return tok.build_inputs_with_special_tokens(ids)


def make_global_mask(input_ids, family, tok):
    """LED/PRIMERA need global attention: first token (+ <doc-sep> for PRIMERA)."""
    if family not in ("led", "primera"):
        return None
    g = torch.zeros_like(input_ids)
    g[:, 0] = 1
    if family == "primera":
        sid = tok.convert_tokens_to_ids("<doc-sep>")
        if sid is not None and sid != tok.unk_token_id:
            g[input_ids == sid] = 1
    return g


class HFSummarizer:
    def __init__(self, name, spec, gen_cfg, checkpoint=None, max_input=None, device=None):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.name, self.spec, self.gen_cfg = name, spec, gen_cfg
        self.device = device or get_device()
        ckpt = checkpoint or spec["checkpoint"]
        self.max_input = max_input or spec["practical"]
        self.tok = AutoTokenizer.from_pretrained(ckpt)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(ckpt, torch_dtype=infer_dtype(self.device))
        self.model.to(self.device).eval()

    def summarize(self, documents):
        ids = build_multidoc_ids(documents, self.tok, self.max_input, self.spec["prefix"], self.spec["sep"])
        input_ids = torch.tensor([ids], device=self.device)
        kw = {}
        g = make_global_mask(input_ids, self.spec["family"], self.tok)
        if g is not None:
            kw["global_attention_mask"] = g
        with torch.no_grad():
            out = self.model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                      **self.gen_cfg, **kw)
        return self.tok.decode(out[0], skip_special_tokens=True).strip()
