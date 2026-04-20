from fastapi import FastAPI, Depends, HTTPException, BackgroundTasks
from sqlalchemy.orm import Session
from typing import List, Optional
import uvicorn

from .database import get_db, init_db, Document
from .rag import rag_engine
from .llm_utils import get_embeddings, summarize_content, generate_answer, AgentWorkflow
from .processing import async_io_task, DataProcessor
from .utils import get_cached_config
import logging

# Setup Logging
logger = logging.getLogger(__name__)

# --- Configuration Store ---
CONFIG = {
    "model_name": "gemini-1.5-flash",
    "embedding_model": "text-embedding-004",
    "vector_db_path": "./faiss_index",
    "chunk_size": 500,
    "top_k_results": 3,
    "max_tokens": 1024,
    "temperature": 0.7,
    "debug_mode": True,
    "redis_url": "redis://localhost:6379/0",
    "database_url": "sqlite:///./app_data.db"
}


app = FastAPI(title="Intelligent Knowledge Management API")

@app.get("/test")
def test_page():
    return {"status": "The test page is working!"}

# --- Unified Resource Management ---

@app.get("/resources/{resource_type}")
async def list_resources(resource_type: str, db: Session = Depends(get_db)):
    """
    Unified endpoint to list all items of a specific type (settings or documents).
    """
    if resource_type == "settings":
        return CONFIG
    elif resource_type == "documents":
        docs = db.query(Document).all()
        return [{"id": d.id, "filename": d.filename, "summary": d.summary} for d in docs]
    else:
        raise HTTPException(status_code=400, detail="Invalid resource type. Use 'settings' or 'documents'.")

@app.get("/resources/{resource_type}/{identifier}")
async def get_resource(resource_type: str, identifier: str, db: Session = Depends(get_db)):
    """
    Unified endpoint to get a specific item by its key or ID.
    """
    # Case 1: Settings
    if resource_type == "settings":
        if identifier in CONFIG:
            return {"key": identifier, "value": CONFIG[identifier]}
        raise HTTPException(status_code=404, detail=f"Setting '{identifier}' not found")
    
    # Case 2: Documents
    elif resource_type == "documents":
        try:
            doc_id = int(identifier)
            doc = db.query(Document).filter(Document.id == doc_id).first()
            if not doc:
                raise HTTPException(status_code=404, detail="Document not found")
            return {
                "id": doc.id,
                "filename": doc.filename,
                "summary": doc.summary,
                "content": doc.content
            }
        except ValueError:
            raise HTTPException(status_code=400, detail="Document ID must be a number")
            
    raise HTTPException(status_code=400, detail="Invalid resource type.")

@app.on_event("startup")
async def on_startup():
    init_db()
    # Re-index existing documents from the database into the RAG engine
    db = next(get_db())
    try:
        docs = db.query(Document).all()
        if docs:
            logger.info(f"Re-indexing {len(docs)} documents from database...")
            for doc in docs:
                chunks = rag_engine.chunk_text(doc.content)
                # No embeddings needed for Keyword search
                rag_engine.add_documents(chunks, None, doc.id)
            logger.info("Re-indexing complete.")
    finally:
        db.close()

@app.get("/")
async def root():
    return {"message": "Welcome to the Intelligent Backend System"}

@app.post("/upload/")
async def upload_document(filename: str, content: str, db: Session = Depends(get_db)):
    """
    API endpoint: Handles data processing, LLM summarization, and SQL storage.
    """
    try:
        logger.info(f"Uploading document: {filename}")
        # 1. Summarize using LLM
        summary = await summarize_content(content)
        
        # 2. Store in Relational DB (SQL)
        new_doc = Document(filename=filename, content=content, summary=summary)
        db.add(new_doc)
        db.commit()
        db.refresh(new_doc)
        
        # 3. RAG Pipeline: Chunk and Store for Keyword Search
        chunks = rag_engine.chunk_text(content)
        rag_engine.add_documents(chunks, None, new_doc.id)
        
        return {"id": new_doc.id, "summary": summary}
    except Exception as e:
        logger.error(f"Upload failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Backend Error: {str(e)}")

@app.get("/query/")
async def query_rag(q: str, doc_id: Optional[int] = None):
    """
    API endpoint: RAG search integration.
    """
    try:
        # 1. Search for relevant chunks using Keyword Matching (No Embeddings needed)
        results = rag_engine.search(q, doc_id=doc_id)
        
        # 2. Generate a natural language answer using Gemini Flash
        answer = await generate_answer(q, results)
        
        return {
            "answer": answer,
            "sources": results
        }
    except Exception as e:
        logger.error(f"Query failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Search Error: {str(e)}")

@app.post("/process-batch/")
def process_batch(data: List[str], background_tasks: BackgroundTasks):
    """
    API endpoint: Performs parallel math based on text expressions.
    Example input: ["100+200", "10*10", "2**10"]
    """
    processor = DataProcessor()
    results = processor.run_parallel_processing(data)
    background_tasks.add_task(processor.start_background_maintenance)
    return {"batch_results": results}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
