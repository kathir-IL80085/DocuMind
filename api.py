from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from loader import load_and_chunk_pdf
from embedder import get_embedder, embed_chunks
from vectorstore import get_qdrant_client, create_collection, store_chunks
from retriever import retrieve_and_rerank
from generator import generate_answer
from dotenv import load_dotenv
import shutil
import os

load_dotenv()

app = FastAPI()

embedder = get_embedder()
client = get_qdrant_client()

class QueryRequest(BaseModel):
    question: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/upload")
def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files allowed")
    
    temp_path = f"temp_{file.filename}"
    
    try:
        with open(temp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        
        chunks = load_and_chunk_pdf(temp_path)
        embeddings = embed_chunks(chunks, embedder)
        vector_size = len(embeddings[0])
        create_collection(client, vector_size)
        store_chunks(client, chunks, embeddings)
        
        return {
            "message": "PDF uploaded and processed successfully",
            "filename": file.filename,
            "chunks_stored": len(chunks)
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.post("/query")
def query(request: QueryRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    
    try:
        chunks = retrieve_and_rerank(request.question, client, embedder)
        result = generate_answer(request.question, chunks)
        return {
            "question": request.question,
            "answer": result["answer"],
            "sources": result["sources"]
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))