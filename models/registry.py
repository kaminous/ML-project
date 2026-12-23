"""Registry of the six baselines (spec section 4). One table instead of six near-identical files.

`checkpoint`   : public checkpoint used for ZERO-SHOT evaluation (Tier A).
`ft_checkpoint`: starting point for fine-tuning on NewsSumm (Tier B); None = not feasible on 6 GB VRAM.
Descriptions are summaries from the original papers/model cards; verify against the cards you download.
IMPORTANT: public checkpoints were trained on DIFFERENT data (see `checkpoint_note`), so Tier-A numbers
are not a like-for-like comparison with a model fine-tuned on NewsSumm. Report both tiers separately.
"""
BASELINES = {
    "bart": dict(
        family="bart", checkpoint="facebook/bart-large-cnn", arch_max=1024, practical=1024, prefix="", sep="\n",
        ft_checkpoint="facebook/bart-base", ft_max_input=1024, ft_batch=2, ft_accum=8, ft_optimizer="adamw", ft_lr=5e-5,
        checkpoint_note="Fine-tuned on CNN/DailyMail (single-document news).",
        architecture="Transformer encoder-decoder; bidirectional encoder, autoregressive decoder; pretrained as a "
                     "denoising autoencoder (text infilling, sentence permutation).",
        strengths="Fluent abstractive output; strong fine-tuning results; small/base variants fit on 6 GB.",
        limitations="Full quadratic attention, 1024-token limit; multi-document input must be truncated; "
                    "CNN/DM checkpoint has lead-bias."),
    "pegasus": dict(
        family="pegasus", checkpoint="google/pegasus-multi_news", arch_max=1024, practical=1024, prefix="", sep="\n",
        ft_checkpoint=None, ft_max_input=1024, ft_batch=1, ft_accum=16, ft_optimizer="adafactor", ft_lr=1e-4,
        checkpoint_note="Fine-tuned on Multi-News (multi-document news, US English).",
        architecture="Transformer encoder-decoder pretrained with Gap-Sentence Generation (whole 'important' "
                     "sentences masked and generated).",
        strengths="Pretraining objective resembles summarisation; strong with little fine-tuning data.",
        limitations="568M parameters: fine-tuning does not fit in 6 GB; 1024-token limit; fp16 can be unstable "
                    "(use bf16/fp32)."),
    "t5": dict(
        family="t5", checkpoint="google-t5/t5-base", arch_max=512, practical=512, prefix="summarize: ", sep=" ",
        ft_checkpoint="google-t5/t5-base", ft_max_input=512, ft_batch=2, ft_accum=8, ft_optimizer="adafactor", ft_lr=5e-4,
        checkpoint_note="Original multi-task pretrained checkpoint (its supervised mixture includes CNN/DM; see model card).",
        architecture="Text-to-text encoder-decoder; span-corruption pretraining; relative position biases; every "
                     "task is cast as text generation with a prefix.",
        strengths="Unified framework; relative positions let it run (less reliably) beyond 512 tokens.",
        limitations="Needs the 'summarize: ' prefix; pretrained on 512 tokens; fp16 overflow risk (use bf16/fp32)."),
    "primera": dict(
        family="primera", checkpoint="allenai/PRIMERA", arch_max=4096, practical=4096, prefix="", sep="<doc-sep>",
        ft_checkpoint="allenai/PRIMERA", ft_max_input=2048, ft_batch=1, ft_accum=16, ft_optimizer="adafactor", ft_lr=1e-4,
        checkpoint_note="Pretrained for multi-document summarisation (not task-fine-tuned); see model card.",
        architecture="LED (Longformer-Encoder-Decoder) pretrained with Entity-Pyramid sentence masking; documents "
                     "joined with <doc-sep>; global attention on <s> and <doc-sep>.",
        strengths="Designed for multi-document input; strong zero/few-shot MDS.",
        limitations="Large (~447M): fine-tuning on 6 GB is borderline (needs Adafactor + checkpointing + short input)."),
    "led": dict(
        family="led", checkpoint="allenai/led-base-16384", arch_max=16384, practical=8192, prefix="", sep="\n",
        ft_checkpoint="allenai/led-base-16384", ft_max_input=4096, ft_batch=1, ft_accum=16, ft_optimizer="adamw", ft_lr=3e-5,
        checkpoint_note="Pretrained long-input model, NOT fine-tuned for summarisation: zero-shot output is expected "
                        "to be poor; the fine-tuned tier is the meaningful one.",
        architecture="Longformer-style sliding-window + global attention encoder, BART-style decoder (weights "
                     "initialised from BART, positions extended to 16k).",
        strengths="Linear-in-length encoder attention; handles very long concatenated inputs.",
        limitations="Needs global_attention_mask; long inputs still slow/heavy; practical length limited by VRAM."),
    "bigbird_pegasus": dict(
        family="bigbird_pegasus", checkpoint="google/bigbird-pegasus-large-arxiv", arch_max=4096, practical=4096, prefix="",
        sep="\n", ft_checkpoint=None, ft_max_input=4096, ft_batch=1, ft_accum=16, ft_optimizer="adafactor", ft_lr=1e-4,
        checkpoint_note="Fine-tuned on arXiv papers (scientific domain) -> domain mismatch with news.",
        architecture="PEGASUS encoder-decoder with BigBird block-sparse attention (window + global + random).",
        strengths="Sparse attention enables 4096-token inputs at sub-quadratic cost.",
        limitations="Large (~576M); no news-domain public checkpoint; fine-tuning does not fit in 6 GB."),
}
