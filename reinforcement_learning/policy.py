"""Policy wrapper around the seq2seq generator: sampling, greedy decoding and sequence log-probs."""
import torch


class GeneratorPolicy:
    def __init__(self, checkpoint, device="cuda", gradient_checkpointing=False):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(checkpoint)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint).to(device)
        if gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
        self.pad = self.tok.pad_token_id

    def encode(self, texts, max_len):
        return self.tok(texts, max_length=max_len, truncation=True, padding=True, return_tensors="pt").to(self.device)

    @torch.no_grad()
    def greedy(self, enc, max_new_tokens):
        self.model.eval()
        return self.model.generate(**enc, num_beams=1, do_sample=False, no_repeat_ngram_size=0,
                                   max_new_tokens=max_new_tokens, use_cache=True)

    @torch.no_grad()
    def sample(self, enc, k, max_new_tokens, top_p=0.95):
        self.model.eval()
        return self.model.generate(**enc, num_beams=1, do_sample=True, top_p=top_p, top_k=0,
                                   no_repeat_ngram_size=0, num_return_sequences=k,
                                   max_new_tokens=max_new_tokens, use_cache=True)

    def decode(self, ids):
        return [t.strip() for t in self.tok.batch_decode(ids, skip_special_tokens=True)]

    def sequence_logprob(self, enc_rep, seqs):
        """Length-normalised log pi(y|x) of already generated sequences (teacher-forced pass, with gradients).
        enc_rep must already be repeated to match seqs' batch dimension."""
        dec_in, tgt = seqs[:, :-1], seqs[:, 1:]
        logits = self.model(input_ids=enc_rep["input_ids"], attention_mask=enc_rep["attention_mask"],
                            decoder_input_ids=dec_in).logits.float()
        lp = torch.log_softmax(logits, -1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        mask = (tgt != self.pad).float()
        return (lp * mask).sum(1) / mask.sum(1).clamp(min=1)
