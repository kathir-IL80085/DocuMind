import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

def load_and_chunk_pdf(pdf_path: str):
    text_by_page = []
    
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                text_by_page.append({
                    "text": text,
                    "page": page_num + 1
                })
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " "]
    )
    
    chunks = []
    for page_data in text_by_page:
        page_chunks = splitter.split_text(page_data["text"])
        for chunk in page_chunks:
            chunks.append({
                "text": chunk,
                "page": page_data["page"],
                "source": pdf_path
            })
    
    return chunks

if __name__ == "__main__":
    chunks = load_and_chunk_pdf("test.pdf")
    print(f"Total chunks: {len(chunks)}")
    print(f"First chunk: {chunks[0]}")