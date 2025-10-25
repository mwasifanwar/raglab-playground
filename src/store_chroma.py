import chromadb, os
def get_client(path="data/index/chroma"):
    return chromadb.PersistentClient(path=path)
