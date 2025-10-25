import os, faiss, numpy as np, orjson
from pathlib import Path

def build_faiss(vectors, metadatas, out_dir):
    dim = vectors.shape[1]
    idx = faiss.IndexFlatIP(dim); idx.add(vectors)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    faiss.write_index(idx, os.path.join(out_dir,"faiss.index"))
    with open(os.path.join(out_dir,"meta.json"),"wb") as f:
        f.write(orjson.dumps(metadatas))
    return True

def load_faiss(out_dir):
    idx = faiss.read_index(os.path.join(out_dir,"faiss.index"))
    import json, orjson
    metas = orjson.loads(open(os.path.join(out_dir,"meta.json"),"rb").read())
    return idx, metas
