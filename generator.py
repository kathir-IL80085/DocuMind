from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv

load_dotenv()

def generate_answer(question: str, chunks: list):
    context = "\n\n".join([
        f"[Page {chunk['page']}]: {chunk['text']}"
        for chunk in chunks
    ])
    
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0
    )
    
    messages = [
        SystemMessage(content="""you are a document assistant that 
                      answers questions based on the provided context.

                      if you could not find the answer, tell that you could not find it and ask the user for more information.
                      
                      if the user asked anything other than the content of the document, 
                      very politely ask them to focus on the topic of the documentand [consumer protection act of 2019] 
                      or ask them what can u help them with. 
                      
                      always answer polietly
                      reply shortly and concisely.,
                      dont reply with a long response, keep it short and informational,
                      if they greet, greet back."""),
        HumanMessage(content=f"""Context:
{context}

Question: {question}""")
    ]
    
    response = llm.invoke(messages, temperature = 0.7)
    
    sources = [{"page": c["page"], "relevance_score": round(c["relevance_score"], 2)} for c in chunks]
    
    return {
        "answer": response.content,
        "sources": sources
    }
