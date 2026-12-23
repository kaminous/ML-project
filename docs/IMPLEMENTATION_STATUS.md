# CoheraText implementation status

Last code audit: 2026-12-16

## Verified in the supplied working environment

- Python source compiles with `python -m compileall -q .`.
- Offline test suite: 17 tests pass with `python -m pytest -q`.
- `python main.py -h` exposes all documented commands.
- `python main.py smoke-test` executes Agents 1 and 2 and the heuristic reward without downloading models.
- `python main.py models-info` renders the six baseline descriptions.
- Data preprocessing now fails clearly if article-level input has no verified cluster ID, or if a cluster has multiple distinct reference summaries.
- Split leakage fingerprints now use the full normalized text with SHA-256. They detect exact normalized duplicates, not fuzzy duplicates.
- SCST now rejects empty train/validation splits and flushes a final partial gradient-accumulation window.

## Not yet verified / requires user data or external compute

- NewsSumm was inspected (see docs/DATASET_READINESS.md): article-level, no cluster IDs. A derived benchmark (1,630 clusters,
  silver references) was built with utils/event_clustering.py. Its quality has only been eyeballed; the 50-cluster manual
  audit (cluster_audit_sample.csv) is still TODO, and the dataset's Zenodo license is unverified.
- The project runtime used for this audit does not have `transformers`, `sentence-transformers`, `rouge-score`, or
  `bert-score` installed. Model loading, tokenizer compatibility, transformer NLI, BERTScore, SFT, SCST, and the six
  transformer baselines have therefore not been executed here.
- No model checkpoints, predictions, evaluation scores, or trained weights are included. No performance claims can
  be made until experiments are run.
- The current policy-gradient implementation is self-critical REINFORCE (SCST) for the generator only. The packing
  and aggregation agents are deterministic. This is **not MARL**. PPO and learned policies for Agents 1 and 2 are not
  implemented.
- QAGS and QAFactEval are export-only integrations. FactCC is optional and its checkpoint/label mapping must be
  verified before use.
- Ablations are inference-time component removals unless each variant is independently retrained.

## Hardware guidance

The target machine described in the project notes has an RTX 3050 6 GB and 16 GB RAM. Use sequential model runs,
small batches, gradient accumulation, short pilot subsets, and BART-base for the initial generator. Large-model
fine-tuning and full-scale NewsSumm experiments may require a cloud GPU. Do not run multiple large checkpoints at once.

## Completion criteria

Do not call the research project experimentally complete until all of the following exist:

1. Verified dataset version, license, schema, and defensible multi-document cluster/reference construction.
2. Reproducible train/validation/test split manifest and leakage audit.
3. Successful inference logs for all six baselines and the proposed pipeline.
4. Successful SFT and RL training logs, with exact method described accurately.
5. Per-sample predictions and metric files for all compared systems.
6. Ablation results, paired statistical tests, and a manual factuality audit.
7. Reproducible environment and run instructions.

If the research claim specifically requires **multi-agent reinforcement learning**, an additional design and implementation
phase is required to make more than the generator a learned policy and to define inter-agent actions, observations,
coordination, and shared/individual reward signals.
