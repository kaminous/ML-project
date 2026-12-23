# CoheraText - design notes (what is implemented, and what is not)

## Pipeline
documents -> **Agent 1** (sentence split, SBERT, salience, budgeted MMR packing, provenance) -> **Agent 2**
(entity alignment, cross-document attention support, claim grouping, redundancy merge, NLI + numeric contradiction
detection, source-attributed serialisation) -> **Agent 3** (BART encoder-decoder, SFT then RL) -> summary + per-sentence
source trace.

## RL formulation (reinforcement_learning/environment.py)
Episodic MDP. State = (Agent-2 input x, decoded prefix). Action = next token. Policy = BART decoder. Reward = terminal
composite R = w1*Fact + w2*Cov + w3*Coh + w4*Rel - w5*Red - w6*Len. Algorithm = self-critical REINFORCE (greedy baseline)
mixed with the ML loss. Rewards are computed with MiniLM + a small NLI model; evaluation uses *different* models.

| Claim | Status |
|---|---|
| Supervised baseline before RL | implemented (`main.py sft`) |
| REINFORCE/SCST on the generator | implemented (`main.py rl`) |
| PPO | NOT implemented (does not fit 6 GB comfortably); SCST is the documented choice |
| Learned Agent 1 / Agent 2 | NOT implemented - they are deterministic, non-learned |
| Multi-agent RL / CTDE | NOT implemented. One learned policy => single-agent RL. Do not call this MARL. |

## Evaluation honesty
* Implemented automatically: ROUGE-1/2/L, BERTScore, NLI-based factual support, unsupported-sentence rate,
  entity/number hallucination rates, reference coverage, source-document coverage, redundancy, length, coherence *proxy*.
* FactCC: optional wrapper (verify the checkpoint id yourself).
* QAGS / QAFactEval: NOT implemented; `evaluation.factuality.export_for_external` writes files for the official tools.
* Automatic factuality is not human-verified factuality: audit >= 50-100 summaries manually before claiming anything.
* Statistics: bootstrap CIs over test items, paired bootstrap + Wilcoxon, Cohen's d_z, Holm correction. Decoding is
  deterministic (beam search), so "repeated runs" means repeated *training* seeds (`--set seed=...`), which you must run yourself.

## Known limitations
* Ablations other than `no_rl` are inference-time (generator not retrained per variant).
* Thresholds (tau_*) are provisional and were calibrated by reasoning, not by data; tune on validation.
* Contradiction detection is NLI + a numeric heuristic: expect false positives (different aspects of an event) and
  misses. The SFT targets (human references) contain no hedging language, so the generator may not verbalise conflicts.
* Entity extraction is a capitalisation heuristic (no spaCy), weaker on Indian names/ALLCAPS headlines.
* Sentence-level NLI evidence misses multi-sentence inference, so it under-estimates support.
