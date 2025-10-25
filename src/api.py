from fastapi import FastAPI
from pydantic import BaseModel
from .pipeline import answer

app = FastAPI(title="RAGLab API")

class Q(BaseModel):
    question: str

@app.post("/answer")
def ans(q: Q):
    return answer(q.question)
