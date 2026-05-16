from langchain_core.tools import tool
from services.vector_store import vector_store_service

@tool
def retrieve_documents(query: str) -> str:
    """
    Search the local knowledge base for information related to the user's query.
    Use this tool whenever you need to find specific facts, details, or clauses from the user's private documents.
    """
    results = vector_store_service.retrieve(query)
    if not results:
        return "No relevant documents found in the database."
    
    # Format the retrieved chunks for the LLM
    formatted_results = "\n\n---\n\n".join([f"Source snippet:\n{doc.page_content}" for doc in results])
    return f"Found the following information from the documents:\n\n{formatted_results}"
