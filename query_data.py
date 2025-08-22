# query_data.py
import os
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA
from dotenv import load_dotenv

load_dotenv()

# Path where Chroma DB persists
CHROMA_PATH = "chroma"

def load_chroma():
    """Load Chroma DB safely."""
    try:
        embedding_function = OpenAIEmbeddings()
        db = Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=embedding_function
        )
        return db
    except Exception as e:
        raise RuntimeError(f"Error loading Chroma DB: {str(e)}")

def build_qa_chain():
    """Build a RetrievalQA chain for flexible paragraph answers."""
    db = load_chroma()
    retriever = db.as_retriever(search_kwargs={"k": 4})
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.3)  # low temp for factual answers
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True  # keep sources for traceability
    )
    return qa_chain

def search_db(query_text: str):
    """
    Query the Chroma DB with LLM synthesis.
    Returns answer + sources (no raw chunks).
    """
    try:
        qa_chain = build_qa_chain()
        result = qa_chain.invoke({"query": query_text})

        # Collect sources (if retriever attaches them)
        sources = []
        if "source_documents" in result:
            sources = [
                doc.metadata.get("source", "Unknown")
                for doc in result["source_documents"]
            ]

        return {
            "response": result["result"],  # nice paragraph answer
            "sources": sources
        }

    except Exception as e:
        return {
            "response": f"⚠️ Error while searching: {str(e)}",
            "sources": []
        }

def search_query(query_text: str):
    """Wrapper for Flask"""
    return search_db(query_text)
