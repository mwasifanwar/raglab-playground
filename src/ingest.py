import argparse, os, glob, orjson
from PyPDF2 import PdfReader
from markdown import markdown
from bs4 import BeautifulSoup
from .utils import cfg
from .chunking import recursive_chunks, semantic_chunks
from .embed import encode
from .store_faiss import build_faiss

def read_text(path):
    ext = os.path.splitext(path)[1].lower()
    if ext==".pdf":
        r = PdfReader(path)
        return "\n".join([p.extract_text() or "" for p in r.pages])
    elif ext in (".md",".markdown"):
        html = markdown(open(path,encoding="utf-8").read())
        return BeautifulSoup(html,"html.parser").get_text("\n")
    else:
        return open(path, "r", encoding="utf-8", errors="ignore").read()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs_dir", default="data/docs")
    ap.add_argument("--out_dir", default="data/index")
    args = ap.parse_args()

    c = cfg()
    docs=[]
    for p in glob.glob(os.path.join(args.docs_dir,"*")):
        if os.path.isfile(p):
            text = read_text(p)
            chunks = recursive_chunks(text, c["chunking"]["target_chars"], c["chunking"]["overlap_chars"]) \
                     if c["chunking"]["method"]=="recursive" else \
                     semantic_chunks(text, c["chunking"]["semantic_min_chars"], c["chunking"]["semantic_max_chars"])
            for i,ch in enumerate(chunks):
                docs.append({"id": f"{os.path.basename(p)}::{i}", "source": os.path.basename(p), "text": ch})

    import numpy as np
    X = encode([d["text"] for d in docs], os.getenv("EMBED_MODEL","sentence-transformers/all-MiniLM-L6-v2"))
    build_faiss(X, docs, args.out_dir)
    print(f"Built FAISS index with {len(docs)} chunks at {args.out_dir}")
