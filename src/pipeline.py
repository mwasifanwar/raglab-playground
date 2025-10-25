import numpy as np
from .utils import cfg, env
from .embed import encode
from .store_faiss import load_faiss
from .retrievers import BM25Retriever, dense_search, hybrid_merge
from .rerank import rerank
from .generators import generate

SYSTEM_BRACKETS = "Answer concisely. Use the provided context only. Cite sources like [doc::chunk]. If unknown, say you don't know."
PROMPT = "Question: {q}\n\nContext:\n{ctx}\n\nAnswer with citations."

def answer(question: str):
    c = cfg()
    idx, metas = load_faiss("data/index")
    qv = encode([question], env("EMBED_MODEL"))
    dense_hits = dense_search(qv, idx, metas, top_k=max(c["index"]["top_k"], c["rerank"]["top_k"]))
    bm25 = BM25Retriever(metas)
    bm_hits = bm25.search(question, top_k=max(c["index"]["top_k"], c["rerank"]["top_k"]))
    merged = hybrid_merge(bm_hits, dense_hits, alpha=c["index"]["hybrid_bm25_weight"])
    if c["rerank"]["enabled"]:
        merged = rerank(question, merged[:c["rerank"]["top_k"]], env("RERANK_MODEL"))
    topk = merged[:c["rerank"]["final_k"]] if c["rerank"]["enabled"] else merged[:c["index"]["top_k"]]

    # Guard: if similarity too low (dense score proxy), optionally refuse
    if len(dense_hits)==0 or (dense_hits[0]["score"] < c["guards"]["min_similarity"]):
        return {"answer":"I don't have enough information in the provided documents to answer that.", "citations":[]}

    ctx = "\n\n".join([f"[{h['meta']['id']}] {h['text']}" for h in topk])[:c["generation"]["max_context_chars"]]
    out = generate(SYSTEM_BRACKETS, PROMPT.format(q=question, ctx=ctx),
                   model=env("LLM_MODEL"), temperature=c["generation"]["temperature"])

    cites = [h["meta"]["id"] for h in topk]
    return {"answer": out, "citations": cites}
