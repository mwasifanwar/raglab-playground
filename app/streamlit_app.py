import streamlit as st
from src.pipeline import answer

st.set_page_config(page_title="RAGLab Playground", layout="wide")
st.title("🧠 RAGLab — Retrieval-Augmented Generation Playground")

q = st.text_input("Ask a question about your documents", "What is the return window?")
if st.button("Ask") and q.strip():
    with st.spinner("Searching & answering..."):
        res = answer(q)
    st.subheader("Answer")
    st.write(res["answer"])
    st.subheader("Citations")
    for c in res["citations"]:
        st.code(c)
st.caption("Tip: add more PDFs/TXT to data/docs and rebuild the index with `python -m src.ingest`.")
