from sentence_transformers import CrossEncoder

_model = None
def rerank(query, passages, model_name):
    global _model
    if _model is None: _model = CrossEncoder(model_name)
    pairs = [[query, p["text"]] for p in passages]
    scores = _model.predict(pairs).tolist()
    for s,p in zip(scores, passages): p["rerank"] = float(s)
    return sorted(passages, key=lambda x: x.get("rerank", x.get("combo",0)), reverse=True)
