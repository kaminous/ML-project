"""Sentence embeddings (Sentence-BERT) with an offline hashing fallback for tests."""
import numpy as np


class Embedder:
    def __init__(self, backend="sbert", model="sentence-transformers/all-MiniLM-L6-v2",
                 batch_size=64, device=None):
        self.backend, self.batch_size = backend, batch_size
        self.cache = {}
        if backend == "sbert":
            import torch
            from sentence_transformers import SentenceTransformer
            device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.model = SentenceTransformer(model, device=device)
            if device == "cuda":
                self.model.half()
            self.dim = self.model.get_sentence_embedding_dimension()
        elif backend == "hashing":
            from sklearn.feature_extraction.text import HashingVectorizer
            self.dim = 4096
            self.vec = HashingVectorizer(n_features=self.dim, ngram_range=(1, 2), alternate_sign=False,
                                         norm="l2", stop_words="english")
        else:
            raise ValueError(backend)

    def _encode_new(self, texts):
        if self.backend == "sbert":
            e = self.model.encode(texts, batch_size=self.batch_size, convert_to_numpy=True,
                                  normalize_embeddings=True, show_progress_bar=False)
            return e.astype(np.float32)
        return self.vec.transform(texts).toarray().astype(np.float32)

    def encode(self, texts):
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        new = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if new:
            for t, v in zip(new, self._encode_new(new)):
                self.cache[t] = v
            if len(self.cache) > 50000:   # crude memory bound
                self.cache = {t: self.cache[t] for t in texts}
        return np.stack([self.cache[t] for t in texts])
