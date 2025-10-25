from langchain_text_splitters import RecursiveCharacterTextSplitter
import re

def clean_text(t: str):
    t = t.replace("\r","").strip()
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t

def recursive_chunks(text, target=750, overlap=120):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=target, chunk_overlap=overlap,
        separators=["\n\n","\n"," ",""]
    )
    return splitter.split_text(clean_text(text))

def semantic_chunks(text, min_chars=400, max_chars=1200):
    # simple heuristic: split paragraphs, then merge to range [min,max]
    paras = [p.strip() for p in clean_text(text).split("\n\n") if p.strip()]
    out=[]; buf=""
    for p in paras:
        if len(buf)+len(p) < max_chars:
            buf += ("\n\n" if buf else "") + p
        else:
            if len(buf) >= min_chars: out.append(buf); buf = p
            else: buf += "\n\n"+p
    if buf: out.append(buf)
    return out
