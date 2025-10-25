# RAGLab — Retrieval-Augmented Generation Playground

A compact but serious RAG lab you can demo and extend:
- **Ingest** PDFs/TXT/MD → chunk (recursive / semantic) → embed
- **Vector stores**: FAISS (CPU) or Chroma (local db)
- **Retrievers**: BM25 (elastic-free), dense, or hybrid
- **Re-rank** (optional): cross-encoder for top-k refinement
- **LLM backends**: OpenAI / Groq / local OpenAI-compatible
- **Evaluation**: exact/loose match, token-F1, context hit-rate, hallucination proxy
- **UIs**: Streamlit app & FastAPI endpoint

> Educational and portfolio-friendly. Keep secrets in `.env`.

## Quickstart
```bash
git clone https://github.com/<your-username>/raglab-playground.git
cd raglab-playground
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
