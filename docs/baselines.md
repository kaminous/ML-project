# Baselines

## bart
- zero-shot checkpoint: `facebook/bart-large-cnn` (Fine-tuned on CNN/DailyMail (single-document news).)
- architecture max input: 1024 tokens; practical setting here: 1024
- fine-tune starting point: `facebook/bart-base` (None = not feasible on 6 GB)
- architecture: Transformer encoder-decoder; bidirectional encoder, autoregressive decoder; pretrained as a denoising autoencoder (text infilling, sentence permutation).
- strengths: Fluent abstractive output; strong fine-tuning results; small/base variants fit on 6 GB.
- limitations: Full quadratic attention, 1024-token limit; multi-document input must be truncated; CNN/DM checkpoint has lead-bias.

## pegasus
- zero-shot checkpoint: `google/pegasus-multi_news` (Fine-tuned on Multi-News (multi-document news, US English).)
- architecture max input: 1024 tokens; practical setting here: 1024
- fine-tune starting point: `None` (None = not feasible on 6 GB)
- architecture: Transformer encoder-decoder pretrained with Gap-Sentence Generation (whole 'important' sentences masked and generated).
- strengths: Pretraining objective resembles summarisation; strong with little fine-tuning data.
- limitations: 568M parameters: fine-tuning does not fit in 6 GB; 1024-token limit; fp16 can be unstable (use bf16/fp32).

## t5
- zero-shot checkpoint: `google-t5/t5-base` (Original multi-task pretrained checkpoint (its supervised mixture includes CNN/DM; see model card).)
- architecture max input: 512 tokens; practical setting here: 512
- fine-tune starting point: `google-t5/t5-base` (None = not feasible on 6 GB)
- architecture: Text-to-text encoder-decoder; span-corruption pretraining; relative position biases; every task is cast as text generation with a prefix.
- strengths: Unified framework; relative positions let it run (less reliably) beyond 512 tokens.
- limitations: Needs the 'summarize: ' prefix; pretrained on 512 tokens; fp16 overflow risk (use bf16/fp32).

## primera
- zero-shot checkpoint: `allenai/PRIMERA` (Pretrained for multi-document summarisation (not task-fine-tuned); see model card.)
- architecture max input: 4096 tokens; practical setting here: 4096
- fine-tune starting point: `allenai/PRIMERA` (None = not feasible on 6 GB)
- architecture: LED (Longformer-Encoder-Decoder) pretrained with Entity-Pyramid sentence masking; documents joined with <doc-sep>; global attention on <s> and <doc-sep>.
- strengths: Designed for multi-document input; strong zero/few-shot MDS.
- limitations: Large (~447M): fine-tuning on 6 GB is borderline (needs Adafactor + checkpointing + short input).

## led
- zero-shot checkpoint: `allenai/led-base-16384` (Pretrained long-input model, NOT fine-tuned for summarisation: zero-shot output is expected to be poor; the fine-tuned tier is the meaningful one.)
- architecture max input: 16384 tokens; practical setting here: 8192
- fine-tune starting point: `allenai/led-base-16384` (None = not feasible on 6 GB)
- architecture: Longformer-style sliding-window + global attention encoder, BART-style decoder (weights initialised from BART, positions extended to 16k).
- strengths: Linear-in-length encoder attention; handles very long concatenated inputs.
- limitations: Needs global_attention_mask; long inputs still slow/heavy; practical length limited by VRAM.

## bigbird_pegasus
- zero-shot checkpoint: `google/bigbird-pegasus-large-arxiv` (Fine-tuned on arXiv papers (scientific domain) -> domain mismatch with news.)
- architecture max input: 4096 tokens; practical setting here: 4096
- fine-tune starting point: `None` (None = not feasible on 6 GB)
- architecture: PEGASUS encoder-decoder with BigBird block-sparse attention (window + global + random).
- strengths: Sparse attention enables 4096-token inputs at sub-quadratic cost.
- limitations: Large (~576M); no news-domain public checkpoint; fine-tuning does not fit in 6 GB.
