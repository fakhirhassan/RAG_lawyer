# query_data.py
import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone

load_dotenv()

# Initialize Pinecone
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
INDEX_NAME = "ragnewapp"  # same as in create_database.py

# Load Pinecone vectorstore
def load_pinecone_vectorstore():
    try:
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        vectorstore = PineconeVectorStore(
            index_name=INDEX_NAME,
            embedding=embeddings,
            pinecone_client=pc
        )
        return vectorstore
    except Exception as e:
        raise RuntimeError(f"Error loading Pinecone vectorstore: {e}")

# Build RetrievalQA chain
def build_qa_chain():
    vectorstore = load_pinecone_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.3)
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True
    )
    return qa_chain

def search_db(query_text: str):
    """Query Pinecone and return answer + sources."""
    try:
        qa_chain = build_qa_chain()
        result = qa_chain.invoke({"query": query_text})

        # Collect sources
        sources = []
        if "source_documents" in result:
            sources = [
                doc.metadata.get("text", "Unknown")  # text is stored in Pinecone metadata
                for doc in result["source_documents"]
            ]

        return {
            "response": result["result"],
            "sources": sources
        }
    except Exception as e:
        return {
            "response": f"⚠️ Error while searching: {str(e)}",
            "sources": []
        }

def search_query(query_text: str):
    return search_db(query_text)
