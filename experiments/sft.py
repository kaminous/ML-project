"""Supervised fine-tuning for the CoheraText generator AND for the fine-tuned baselines (same trainer => fair)."""
import math
import os

import torch

from models.hf_summarizer import build_multidoc_ids, make_global_mask
from utils.logging import JsonlLogger, get_logger

log = get_logger()


def _precision(p):
    if not torch.cuda.is_available() or p == "fp32":
        return None
    if p in ("auto", "bf16") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


class Seq2SeqRows(torch.utils.data.Dataset):
    """rows with 'input' (already serialised text)  OR  'documents' (raw docs -> multidoc concat); 'target' = summary."""

    def __init__(self, rows, tok, max_in, max_tgt, spec=None):
        self.rows, self.tok, self.max_in, self.max_tgt, self.spec = rows, tok, max_in, max_tgt, spec

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        if "input" in r:
            ids = self.tok(r["input"], max_length=self.max_in, truncation=True).input_ids
        else:
            ids = build_multidoc_ids(r["documents"], self.tok, self.max_in, self.spec["prefix"], self.spec["sep"])
        lab = self.tok(text_target=r["target"], max_length=self.max_tgt, truncation=True).input_ids
        return ids, lab


def make_collate(tok, family):
    def collate(batch):
        L = max(len(x) for x, _ in batch)
        T = max(len(y) for _, y in batch)
        ids = torch.full((len(batch), L), tok.pad_token_id)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        lab = torch.full((len(batch), T), -100)
        for i, (x, y) in enumerate(batch):
            ids[i, :len(x)] = torch.tensor(x)
            att[i, :len(x)] = 1
            lab[i, :len(y)] = torch.tensor(y)
        out = {"input_ids": ids, "attention_mask": att, "labels": lab}
        g = make_global_mask(ids, family, tok)
        if g is not None:
            out["global_attention_mask"] = g
        return out
    return collate


def run_sft(init_checkpoint, out_dir, train_rows, val_rows, hp, max_in, family="bart", spec=None, seed=42,
            log_path=None):
    if not train_rows:
        raise ValueError("Training data is empty. Run dataset preparation and build the training inputs first.")
    if not val_rows:
        raise ValueError("Validation data is empty. Prepare a non-empty validation split before fine-tuning.")
    if not torch.cuda.is_available():
        raise RuntimeError("SFT currently requires a CUDA GPU. Install a CUDA-enabled PyTorch build and verify torch.cuda.is_available().")
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup
    from transformers.optimization import Adafactor
    torch.manual_seed(seed)
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(init_checkpoint)
    model = AutoModelForSeq2SeqLM.from_pretrained(init_checkpoint).to(dev)
    if hp.get("gradient_checkpointing"):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    if hp.get("max_train_samples"):
        train_rows = train_rows[: hp["max_train_samples"]]
    val_rows = val_rows[: hp.get("max_val_samples", 300)]
    mk = lambda rows: Seq2SeqRows(rows, tok, max_in, hp["max_target_tokens"], spec)
    col = make_collate(tok, family)
    tl = torch.utils.data.DataLoader(mk(train_rows), batch_size=hp["batch_size"], shuffle=True, collate_fn=col)
    vl = torch.utils.data.DataLoader(mk(val_rows), batch_size=hp["batch_size"], shuffle=False, collate_fn=col)
    if hp.get("optimizer", "adamw") == "adafactor":
        opt = Adafactor(model.parameters(), lr=hp["lr"], scale_parameter=False, relative_step=False,
                        warmup_init=False, weight_decay=hp.get("weight_decay", 0.0))
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp.get("weight_decay", 0.01))
    accum = hp["grad_accum"]
    total = math.ceil(len(tl) / accum) * hp["epochs"]
    sched = get_linear_schedule_with_warmup(opt, int(hp.get("warmup_ratio", 0.05) * total), total)
    dt = _precision(hp.get("precision", "auto"))
    scaler = torch.cuda.amp.GradScaler(enabled=(dt == torch.float16))
    jl = JsonlLogger(log_path or os.path.join(out_dir, "train_log.jsonl"))
    best, step = float("inf"), 0
    try:
        for ep in range(hp["epochs"]):
            model.train()
            for i, b in enumerate(tl):
                b = {k: v.to(dev) for k, v in b.items()}
                with torch.autocast("cuda", dtype=dt or torch.float32, enabled=dt is not None):
                    loss = model(**b).loss / accum
                scaler.scale(loss).backward()
                if (i + 1) % accum == 0 or i + 1 == len(tl):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    step += 1
                    if step % 20 == 0:
                        jl.log(epoch=ep, step=step, train_loss=float(loss) * accum, lr=sched.get_last_lr()[0])
                        log.info(f"[SFT] ep{ep} step {step}/{total} loss {float(loss) * accum:.3f}")
            model.eval()
            vs = []
            with torch.no_grad():
                for b in vl:
                    b = {k: v.to(dev) for k, v in b.items()}
                    with torch.autocast("cuda", dtype=dt or torch.float32, enabled=dt is not None):
                        vs.append(float(model(**b).loss))
            v = sum(vs) / max(1, len(vs))
            jl.log(epoch=ep, step=step, val_loss=v)
            log.info(f"[SFT] epoch {ep} val_loss {v:.4f}")
            if v < best:
                best = v
                os.makedirs(out_dir, exist_ok=True)
                model.save_pretrained(out_dir)
                tok.save_pretrained(out_dir)
    except torch.cuda.OutOfMemoryError:
        log.error("CUDA out of memory. Lower batch_size (keep batch*grad_accum), max input length, enable "
                  "gradient_checkpointing, or use optimizer: adafactor.")
        raise
    del model, opt
    torch.cuda.empty_cache()
    return {"best_val_loss": best, "out_dir": out_dir}
