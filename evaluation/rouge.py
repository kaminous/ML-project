def rouge_per_sample(preds, refs):
    """ROUGE-1/2/L F1 (stemmed) per sample. rouge_score expects score(target, prediction)."""
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rows = []
    for p, r in zip(preds, refs):
        s = sc.score(r, p)
        rows.append({"rouge1": s["rouge1"].fmeasure, "rouge2": s["rouge2"].fmeasure, "rougeL": s["rougeL"].fmeasure})
    return rows
