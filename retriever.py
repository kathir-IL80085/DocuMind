import cohere
from dotenv import load_dotenv
import os

load_dotenv()

COLLECTION_NAME = "documind"
co = cohere.Client(os.getenv("COHERE_API_KEY"))

def retrieve_and_rerank(question: str, client, embedder, top_k: int = 10, top_n: int = 3):
    question_embedding = embedder.embed_query(question)
    
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=question_embedding,
        limit=top_k
    ).points
    
    documents = [r.payload["text"] for r in results]
    
    reranked = co.rerank(
        model="rerank-english-v3.0",
        query=question,
        documents=documents,
        top_n=top_n
    )
    
    top_chunks = []
    for r in reranked.results:
        original = results[r.index]
        top_chunks.append({
            "text": original.payload["text"],
            "page": original.payload["page"],
            "source": original.payload["source"],
            "relevance_score": r.relevance_score
        })
    
    return top_chunks