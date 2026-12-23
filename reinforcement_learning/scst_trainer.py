"""Self-critical sequence training (REINFORCE with a greedy-decoding baseline) for the generator.

Why SCST and not PPO here: PPO needs a value head + frozen reference model + several rollouts, which does not fit
comfortably in 6 GB next to the reward models. SCST is a policy-gradient method (REINFORCE) whose baseline is the
reward of the greedy output; it is the standard RL method for summarisation and is genuinely implemented below.
Loss = gamma * L_RL + (1 - gamma) * L_ML, where L_RL = -(R(sample) - R(greedy)) * mean-token-logprob(sample).
"""
import os
import random

import numpy as np
import torch

from reinforcement_learning.environment import SummarizationEnv
from reinforcement_learning.policy import GeneratorPolicy
from utils.logging import JsonlLogger, get_logger

log = get_logger()


def _autocast(precision):
    if not torch.cuda.is_available() or precision == "fp32":
        return torch.autocast("cuda", enabled=False)
    dt = torch.bfloat16 if (precision in ("auto", "bf16") and torch.cuda.is_bf16_supported()) else torch.float16
    return torch.autocast("cuda", dtype=dt)


def validate(policy, env, rows, max_in, max_new):
    if not rows:
        raise ValueError("Validation split is empty; prepare a non-empty validation set before RL training.")
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    comps, rl = [], []
    for i in range(0, len(rows), 4):
        b = rows[i:i + 4]
        enc = policy.encode([r["input"] for r in b], max_in)
        with _autocast("auto"):
            summ = policy.decode(policy.greedy(enc, max_new))
        comps += env.terminal_rewards(summ, b)
        rl += [sc.score(r["target"], s)["rougeL"].fmeasure for r, s in zip(b, summ)]
    out = {k: float(np.mean([c[k] for c in comps])) for k in comps[0]}
    out["rougeL"] = float(np.mean(rl))
    return out


def train_scst(cfg, reward_fn, train_rows, val_rows, out_dir, init_checkpoint=None, steps=None, seed=42,
               log_name="rl_train"):
    rc, gc = cfg["rl"], cfg["generator"]
    steps = steps or rc["steps"]
    if not train_rows:
        raise ValueError("Training split is empty; prepare training data before RL training.")
    if steps < 1:
        raise ValueError("RL steps must be at least 1.")
    if not torch.cuda.is_available():
        raise RuntimeError("SCST training currently requires a CUDA GPU. Install a CUDA-enabled PyTorch build and verify torch.cuda.is_available().")
    random.seed(seed)
    torch.manual_seed(seed)
    policy = GeneratorPolicy(init_checkpoint or gc["checkpoint_sft"], device="cuda")
    env = SummarizationEnv(reward_fn, rc["max_new_tokens"])
    opt = torch.optim.AdamW(policy.model.parameters(), lr=rc["lr"], weight_decay=0.01)
    jl = JsonlLogger(os.path.join(cfg["paths"]["outputs"], "logs", f"{log_name}.jsonl"))
    K, B, accum, gamma = rc["num_samples"], rc["batch_size"], rc["grad_accum"], rc["gamma_rl"]
    val_rows = val_rows[: rc["val_samples"]]
    best, history, order = -1e9, [], []
    base = validate(policy, env, val_rows, gc["max_input_tokens"], rc["max_new_tokens"])
    jl.log(step=0, split="val", **base)
    log.info(f"[RL] initial val: {base}")
    best = base["total"]
    policy.model.save_pretrained(out_dir)
    policy.tok.save_pretrained(out_dir)
    run = []
    for step in range(1, steps + 1):
        if not order:
            order = list(range(len(train_rows)))
            random.shuffle(order)
        batch = [train_rows[order.pop()] for _ in range(min(B, len(order)))]
        enc = policy.encode([r["input"] for r in batch], gc["max_input_tokens"])
        with _autocast(rc.get("precision", "auto")):
            greedy_ids = policy.greedy(enc, rc["max_new_tokens"])
            samp_ids = policy.sample(enc, K, rc["max_new_tokens"], rc["sample_top_p"])
        g_txt, s_txt = policy.decode(greedy_ids), policy.decode(samp_ids)
        r_g = env.terminal_rewards(g_txt, batch)
        rep_rows = [r for r in batch for _ in range(K)]
        r_s = env.terminal_rewards(s_txt, rep_rows)
        adv = torch.tensor([r_s[i]["total"] - r_g[i // K]["total"] for i in range(len(r_s))], device="cuda")
        policy.model.train()
        enc_rep = {k: v.repeat_interleave(K, dim=0) for k, v in enc.items()}
        with _autocast(rc.get("precision", "auto")):
            lp = policy.sequence_logprob(enc_rep, samp_ids)
            loss_rl = -(adv.detach() * lp).mean()
        (gamma * loss_rl / accum).backward()
        labels = policy.tok([r["target"] for r in batch], max_length=cfg["sft"]["generator"]["max_target_tokens"],
                            truncation=True, padding=True, return_tensors="pt").input_ids.to("cuda")
        labels[labels == policy.pad] = -100
        with _autocast(rc.get("precision", "auto")):
            loss_ml = policy.model(**enc, labels=labels).loss
        ((1 - gamma) * loss_ml / accum).backward()
        if step % accum == 0 or step == steps:
            # Flush a final partial accumulation window instead of silently discarding its gradients.
            torch.nn.utils.clip_grad_norm_(policy.model.parameters(), rc["grad_clip"])
            opt.step()
            opt.zero_grad(set_to_none=True)
        rec = {"step": step, "reward_sample": float(np.mean([r["total"] for r in r_s])),
               "reward_greedy": float(np.mean([r["total"] for r in r_g])), "loss_rl": float(loss_rl),
               "loss_ml": float(loss_ml), "mean_len_words": float(np.mean([len(t.split()) for t in s_txt]))}
        rec.update({f"greedy_{k}": float(np.mean([r[k] for r in r_g])) for k in r_g[0] if k != "total"})
        jl.log(split="train", **rec)
        run.append(rec["reward_greedy"])
        if step % 25 == 0:
            log.info(f"[RL] step {step}/{steps} greedy_reward(25)={np.mean(run[-25:]):.3f} "
                     f"sample_reward={rec['reward_sample']:.3f} len={rec['mean_len_words']:.0f}w")
        if step % rc["eval_every"] == 0 or step == steps:
            v = validate(policy, env, val_rows, gc["max_input_tokens"], rc["max_new_tokens"])
            jl.log(step=step, split="val", **v)
            log.info(f"[RL] val@{step}: {v}")
            history.append((step, v))
            if v["total"] > best:
                best = v["total"]
                policy.model.save_pretrained(out_dir)
                policy.tok.save_pretrained(out_dir)
                log.info(f"[RL] new best val reward {best:.4f} -> saved {out_dir}")
    del policy, opt
    torch.cuda.empty_cache()
    return {"initial_val": base, "history": history, "best_val_reward": best}
