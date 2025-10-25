import numpy as np
from rank_bm25 import BM25Okapi

class BM25Retriever:
    def __init__(self, docs):
        toks = [d["text"].lower().split() for d in docs]
        self.bm = BM25Okapi(toks)
        self.docs = docs
    def search(self, query, top_k=5):
        scores = self.bm.get_scores(query.lower().split())
        idx = np.argsort(scores)[::-1][:top_k]
        return [{"text": self.docs[i]["text"], "score": float(scores[i]), "meta": self.docs[i]} for i in idx]

def dense_search(query_vec, index, metas, top_k=5):
    import faiss, numpy as np
    D, I = index.search(query_vec, top_k)
    hits=[]
    for score, i in zip(D[0], I[0]):
        if i<0: continue
        hits.append({"text": metas[i]["text"], "score": float(score), "meta": metas[i]})
    return hits

def hybrid_merge(bm25_hits, dense_hits, alpha=0.45):
    # normalize and combine
    def norm(scores):
        s = np.array(scores); 
        if len(s)==0: return s
        s = (s - s.min()) / (s.max() - s.min() + 1e-9)
        return s
    keys={}
    for i,h in enumerate(bm25_hits):
        keys[h["meta"]["id"]] = {"bm":h["score"], "dense":0.0, "text":h["text"], "meta":h["meta"]}
    for h in dense_hits:
        r = keys.get(h["meta"]["id"], {"bm":0.0,"dense":0.0,"text":h["text"],"meta":h["meta"]})
        r["dense"] = max(r["dense"], h["score"]); keys[h["meta"]["id"]] = r
    bm = norm([v["bm"] for v in keys.values()])
    ds = norm([v["dense"] for v in keys.values()])
    ids = list(keys.keys())
    for j,k in enumerate(ids):
        keys[k]["combo"] = alpha*bm[j] + (1-alpha)*ds[j]
    ranked = sorted(keys.values(), key=lambda x: x["combo"], reverse=True)
    return ranked
