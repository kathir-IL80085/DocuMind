from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()

def get_embedder():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

def embed_chunks(chunks: list, embedder):
    texts = [chunk["text"] for chunk in chunks]
    embeddings = embedder.embed_documents(texts)
    return embeddings