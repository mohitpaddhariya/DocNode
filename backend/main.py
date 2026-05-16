import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import HumanMessage, SystemMessage

from services.vector_store import vector_store_service
from agent.graph import agent_executor

app = FastAPI(title="DocNode API", description="Offline Multi-Agent Reasoning Engine Backend")

# Setup CORS for the upcoming Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, restrict this to the Next.js origin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    query: str
    thread_id: str = "default_thread"

class QueryResponse(BaseModel):
    response: str

@app.get("/api/documents")
def get_documents():
    docs = vector_store_service.list_documents()
    return {"documents": docs}

@app.delete("/api/documents/{filename}")
def delete_document(filename: str):
    deleted = vector_store_service.delete_document(filename)
    if deleted > 0:
        return {"status": "success", "message": f"Deleted {filename}"}
    raise HTTPException(status_code=404, detail="Document not found")

@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a PDF document, chunk it, and index it into the local ChromaDB."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported currently.")
    
    os.makedirs("temp_uploads", exist_ok=True)
    file_path = os.path.join("temp_uploads", file.filename)
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    try:
        chunks_added = vector_store_service.ingest_pdf(file_path)
        return {"status": "success", "message": f"Successfully ingested {file.filename} into {chunks_added} chunks."}
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(error_details)
        raise HTTPException(status_code=500, detail=error_details)
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

@app.post("/api/chat", response_model=QueryResponse)
async def chat(request: QueryRequest):
    """Interact with the DocNode Agent."""
    try:
        inputs = {
            "messages": [
                SystemMessage(content="You are DocNode, a highly intelligent and private AI assistant. You have access to the user's private documents via the `retrieve_documents` tool. YOU MUST ALWAYS USE THE `retrieve_documents` TOOL when the user asks about their resume, contracts, or any uploaded files. Do not say you cannot see files, because you CAN see them using the tool. Always query the tool first before answering."),
                HumanMessage(content=request.query)
            ]
        }
        config = {"configurable": {"thread_id": request.thread_id}}
        
        # Invoke the LangGraph agent
        result = agent_executor.invoke(inputs, config)
        
        # Extract the final message content from the agent
        final_message = result["messages"][-1].content
        return QueryResponse(response=final_message)
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "DocNode Backend"}
