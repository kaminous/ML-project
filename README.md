# CoheraText - multi-agent RL multi-document summarisation (NewsSumm)

Three agents (Hamilton Packing -> Cross-Document Aggregation -> Faithful Generator) + SCST reinforcement learning,
compared against BART, PEGASUS, T5, PRIMERA, LED and BigBird-Pegasus. See `docs/DESIGN.md` for exactly what is and is
not implemented (e.g. **single-agent RL on the generator, not MARL**), `docs/baselines.md` for baseline details.

**Status of this code:** offline logic (Agents 1-2, heuristic reward, statistics, and tests) is executable.
The model-dependent components (SBERT, transformer NLI, BART/baselines, SFT, SCST, BERTScore) require dependency
installation, model downloads, and CUDA validation before they can be considered verified. The current RL method is
**single-agent SCST/REINFORCE on Agent 3**, not multi-agent RL; Agents 1 and 2 are deterministic. See
`docs/DESIGN.md`, `docs/DATASET_READINESS.md`, and `docs/IMPLEMENTATION_STATUS.md`.

## 0. Setup (Windows/Linux, Python 3.10-3.12)
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
# 1) install PyTorch with CUDA from https://pytorch.org (pick the command for your driver), then:
pip install -r requirements.txt
python -c "import torch;print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Hugging Face downloads happen automatically on first use (needs internet; a few GB in total).

## 1. Verify the install (no GPU/models needed)
```bash
pytest -q tests          # 17 offline tests
python main.py smoke-test   # prints a generator input built from toy documents
```

## 2. Data: NewsSumm -> a DERIVED multi-document benchmark
**Read `docs/DATASET_READINESS.md` first.** The NewsSumm xlsx has six populated columns and **no cluster/event ID and no
cluster-level summary**: every row is one article with its own human summary. Multi-document clusters therefore have to
be derived (and the reference constructed), which this repo does with an explicit, reproducible protocol.

1. Put `NewsSumm Dataset.xlsx` (Zenodo record 17670865) in `data/raw/`. Check the **Zenodo page for the dataset's own
   license** (the paper is CC BY 4.0; the dataset license was NOT verified here).
2. `python main.py convert-xlsx` - streams the 348k-row xlsx into `data/processed/newssumm.parquet` (~1.5 min, ~700 MB;
   `pandas.read_excel` would need many GB).
3. `python main.py profile-raw` - reproducible profile of what is in the file (`data/processed/raw_profile.json`).
4. `python main.py cluster-events` - exact + near-duplicate collapse, event clustering within +-3 days, >= 2 distinct
   newspapers, silver references (~1.5-2 min, no GPU, no model download). Writes
   `data/processed/newssumm_event_clusters.jsonl`, `event_clustering_report.json` and `cluster_audit_sample.csv`.
5. **Rate `cluster_audit_sample.csv` by hand** (same event? reference faithful?) before trusting any result.
6. `python main.py inspect` (profile of the derived file) then `python main.py prepare` (leak-free splits by calendar
   month, fingerprints verified).

On the author's run (this exact data/config) the protocol produced 1,630 clusters (83% with exactly 2 documents),
split 1,303 / 168 / 159. Treat these as properties of THIS derived benchmark, not of "official NewsSumm MDS".

## 3. Baselines (zero-shot tier) and their cost
```bash
python main.py models-info                                  # architecture / limits table -> docs/baselines.md
python main.py predict --systems bart pegasus t5 primera led bigbird_pegasus --limit 20   # smoke run first
python main.py predict --systems bart pegasus t5 primera led bigbird_pegasus
```
Predictions: `outputs/predictions/*.jsonl` (with seconds and peak GPU MB per sample = computational requirements).
Zero-shot public checkpoints were trained on other data (see registry notes) -> they are NOT like-for-like with a model
fine-tuned on NewsSumm. Fine-tuned tier (feasible on 6 GB): `python main.py sft --target bart|t5|led|primera` then predict `bart_ft` etc.
(PEGASUS and BigBird-Pegasus fine-tuning do not fit in 6 GB; PRIMERA is borderline.)

## 4. CoheraText
```bash
python main.py build-inputs --splits train val              # run Agents 1+2 once, cache inputs
python main.py tune-packing --trials 30                      # (optional) justify Agent-1 weights on validation
python main.py sft --target generator                        # supervised generator  -> checkpoints/generator_sft
python main.py predict --systems coheratext_sft --limit 20   # check the supervised pipeline BEFORE RL
python main.py rl                                            # SCST RL               -> checkpoints/generator_rl
python main.py reward-sweep --steps 150                      # (optional) justify reward weights, then edit config
python main.py predict --systems coheratext bart_ft          # bart_ft = same generator size, no agents (key control)
```
Use `--set key=value` to override any config entry, e.g. `--set rl.steps=500 --set sft.generator.epochs=2`.

## 5. Evaluation, ablations, statistics
```bash
python main.py evaluate --systems bart pegasus t5 primera led bigbird_pegasus bart_ft coheratext_sft coheratext
python main.py ablate --limit 200                            # 6 variants, paired stats vs full model
python main.py report --reference coheratext                 # tables, CIs, paired tests, figures
```
Outputs in `outputs/metrics/` (per-sample CSVs, `summary_all.csv`, `summary_table.md`, `paired_vs_*.csv`,
`computational_requirements.csv`) and `outputs/figures/`. Add `--no-bertscore` for a faster first pass.

## 6. 6 GB VRAM notes
bf16 autocast (Ampere), BART-base generator, batch 2 x accumulation, optional gradient checkpointing and Adafactor.
If you hit CUDA OOM: lower `*.batch_size` (raise `grad_accum`), `generator.max_input_tokens`, or `packing.budget_tokens`.
Run one heavy command at a time (each loads its own models). Timing/throughput are unknown until you measure them.
Close games/browsers: Windows keeps part of the 6 GB for the desktop.

## 7. Rules you must keep when writing the report
No result in this repo is pre-filled. Report only numbers produced by your runs; separate automatic factuality from a
manual audit; say "single-agent RL (SCST) on the generator"; call ablations "inference-time" unless you retrain; only claim
improvements supported by the paired tests in `paired_vs_*.csv`.
