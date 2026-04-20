# Intelligent Knowledge Management System (IKMS)

A comprehensive Python backend demonstrating advanced integrations and AI workflows.

## Features
- **FastAPI Backend**: Async endpoints for high-performance I/O.
- **RAG Engine**: Built-in chunking and FAISS vector indexing.
- **LLM Integration**: OpenAI-powered summarization, extraction, and embeddings.
- **SQL Database**: SQLAlchemy models for persistent relational storage.
- **Concurrency**: Examples of `asyncio`, `threading`, and `multiprocessing`.
- **Caching**: `lru_cache` for configuration and expensive lookups.
- **Profiling**: Utilities to identify bottlenecks in Python code.

## Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Set your OpenAI API key:
   ```bash
   export OPENAI_API_KEY="your_api_key_here"
   # OR create a .env file (recommended)
   ```
3. Run the application:
   ```bash
   python -m app.main
   ```

## API Endpoints
- `POST /upload/`: Uploads text, summarizes it, stores in SQL, and indexes in FAISS.
- `GET /query/`: Searches for similar chunks in the Vector DB.
- `POST /process-batch/`: Parallel CPU processing using `multiprocessing`.
- `GET /config/{key}`: Demonstrates in-memory caching.
- `GET /async-test/`: Demonstrates async I/O workflows.

## Structure
- `app/main.py`: FastAPI routes.
- `app/rag.py`: RAG logic and Vector DB.
- `app/llm_utils.py`: LLM API calls and Agent logic.
- `app/database.py`: SQL models and sessions.
- `app/processing.py`: Concurrency and Profiling.
- `app/utils.py`: Caching and helpers.
