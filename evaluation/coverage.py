"""Information-coverage metrics (embedding-based, evaluation embedder differs from the reward embedder)."""
import numpy as np

from utils.preprocessing import split_sentences


def reference_coverage(summary, reference, embedder, tau=0.6):
    """How much of the reference content is expressed in the summary.
    soft = mean over reference sentences of max cosine to any summary sentence; hard = fraction >= tau."""
    s = split_sentences(summary, 3) or [summary]
    r = split_sentences(reference, 3) or [reference]
    mx = (embedder.encode(r) @ embedder.encode(s).T).max(1)
    return {"coverage_soft": float(mx.mean()), "coverage_hard": float((mx >= tau).mean())}


def source_doc_coverage(summary, src_embs, src_doc_ids, embedder, tau=0.5):
    """Cross-document coverage: fraction of source documents that contain the best match of >=1 summary sentence."""
    s = split_sentences(summary, 3) or [summary]
    sim = embedder.encode(s) @ src_embs.T
    docs = set()
    for i in range(sim.shape[0]):
        j = int(sim[i].argmax())
        if sim[i, j] >= tau:
            docs.add(src_doc_ids[j])
    return {"source_doc_coverage": len(docs) / max(1, len(set(src_doc_ids)))}
