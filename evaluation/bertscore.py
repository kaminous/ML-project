class BERTScoreEvaluator:
    def __init__(self, model_type="roberta-large", batch_size=16, device=None):
        import torch
        from bert_score import BERTScorer
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.scorer = BERTScorer(model_type=model_type, lang="en", batch_size=batch_size, device=device)

    def score(self, preds, refs):
        P, R, F = self.scorer.score(preds, refs)
        return [{"bertscore_p": float(p), "bertscore_r": float(r), "bertscore_f1": float(f)}
                for p, r, f in zip(P, R, F)]
