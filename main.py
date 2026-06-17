from loader import load_and_chunk_pdf
from embedder import get_embedder, embed_chunks
from vectorstore import get_qdrant_client, create_collection, store_chunks
from retriever import retrieve_and_rerank
from generator import generate_answer
from dotenv import load_dotenv

load_dotenv()

def ingest_pdf(pdf_path: str):
    print(f"Loading PDF: {pdf_path}")
    chunks = load_and_chunk_pdf(pdf_path)
    print(f"Total chunks: {len(chunks)}")
    
    embedder = get_embedder()
    print("Embedding chunks...")
    embeddings = embed_chunks(chunks, embedder)
    
    vector_size = len(embeddings[0])
    print(f"Vector size detected: {vector_size}")
    
    client = get_qdrant_client()
    create_collection(client, vector_size)
    store_chunks(client, chunks, embeddings)
    print("PDF ingested successfully.")
    return client, embedder

def ask_question(question: str, client, embedder):
    print(f"\nQuestion: {question}")
    chunks = retrieve_and_rerank(question, client, embedder)
    result = generate_answer(question, chunks)
    print(f"\nAnswer: {result['answer']}")
    print(f"\nSources: {result['sources']}")
    return result

if __name__ == "__main__":
    pdf_path = input("Enter PDF path (or press Enter to skip ingestion): ")
    if pdf_path:
        client, embedder = ingest_pdf(pdf_path)
    else:
        client = get_qdrant_client()
        embedder = get_embedder()
    
    print("\nDocuMind ready. Type 'quit' to exit.\n")
    while True:
        question = input("Ask a question: ")
        if question.lower() == "quit":
            break
        ask_question(question, client, embedder)
    
    client.close()
    print("Goodbye!")

