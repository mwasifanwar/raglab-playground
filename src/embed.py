import numpy as np
from sentence_transformers import SentenceTransformer

_model = None
def load(model_name):
    global _model
    if _model is None: _model = SentenceTransformer(model_name)
    return _model

def encode(texts, model_name):
    m = load(model_name)
    X = m.encode(texts, normalize_embeddings=True)
    return np.asarray(X, dtype="float32")
