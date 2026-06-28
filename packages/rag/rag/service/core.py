"""RAG service core functionality."""
import os
from typing import Any, Dict, List

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_pinecone import PineconeVectorStore

load_dotenv()


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def run_RAG(query: str, chat_history: List[Dict[str, Any]] = []) -> Dict[str, Any]:
    """
    Run RAG pipeline on a query.    
    Args:
        query: User question
        chat_history: Optional chat history for context        
    Returns:
        Dictionary with keys: query, result, source_docs
    """
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    vectorstore = PineconeVectorStore.from_existing_index(
        index_name=os.environ.get("PINECONE_INDEX_NAME", "ur-content-docs"),
        embedding=embeddings,
    )
    chat = ChatOpenAI(
        model_name="gpt-4o-mini",
        temperature=0.7
    )
    
    # Define the retrieval QA prompt template
    retrieval_qa_chat_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant that answers questions based on the provided context. Use the following context to answer the user's question. If the answer is in the context, provide a detailed response. If you cannot find the answer in the context, say so."),
        ("human", "Context: {context}\\n\\nQuestion: {input}"),
    ])
    retriever = vectorstore.as_retriever()
    
    rag_chain = (
        {
            "context": (lambda x: x["input"]) | retriever | format_docs,
            "input": lambda x: x["input"],
        }
        | retrieval_qa_chat_prompt
        | chat
        | StrOutputParser()
    )
    
    retrieve_docs_chain = (lambda x: x["input"]) | vectorstore.as_retriever()
    chain = RunnablePassthrough() \
        .assign(context=retrieve_docs_chain) \
        .assign(answer=rag_chain)

    result = chain.invoke({"input": query, "chat_history": chat_history})

    # Better for Streamlit
    new_result = {
        "query": result["input"],
        "result": result["answer"],
        "source_docs": result["context"]
    }
    return new_result
    
if __name__ == "__main__":
    result = run_RAG("According to Seth Klarman, what is the 'margin of safety' and why is it crucial for a value investor?")
    print(result)
