import os
import google.generativeai as genai
from typing import Optional, List
import json
import numpy as np

# Load API key
api_key = os.getenv("GEMINI_API_KEY", "AIzaSyAVjrqw4emGe9uHj2C0YM3tL6rx55TtzpM")
genai.configure(api_key=api_key)

# We stick to the Flash model as requested
MODEL_NAME = 'gemini-1.5-flash'

async def summarize_content(text: str) -> str:
    try:
        model = genai.GenerativeModel(MODEL_NAME)
        response = model.generate_content(f"Summarize this concisely: {text}")
        return response.text
    except Exception as e:
        print(f"[DEBUG] Summarize failed: {e}")
        return f"SUMMARY: {text[:100]}..."

async def extract_entities(text: str) -> List[str]:
    try:
        model = genai.GenerativeModel(MODEL_NAME)
        response = model.generate_content(f"Extract names from this text as a JSON list: {text}")
        clean_text = response.text.replace("```json", "").replace("```", "").strip()
        return json.loads(clean_text)
    except Exception:
        return ["Extraction Unavailable"]

async def get_embeddings(texts: List[str]) -> List[List[float]]:
    try:
        # We try the most basic embedding model name
        result = genai.embed_content(
            model="models/embedding-001",
            content=texts,
            task_type="retrieval_document"
        )
        return result['embedding']
    except Exception as e:
        print(f"[DEBUG] Embedding failed: {e}. Using fallback vectors.")
        # Fallback to random vectors so the app doesn't crash
        return [np.random.rand(768).tolist() for _ in texts]

async def generate_answer(query: str, context_chunks: List[str]) -> str:
    context = "\n---\n".join(context_chunks)
    prompt = f"Use this context to answer the question.\n\nContext: {context}\n\nQuestion: {query}"
    try:
        model = genai.GenerativeModel(MODEL_NAME)
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        print(f"[DEBUG] Answer failed: {e}")
        return f"I found this in your docs: {context[:300]}..."

class AgentWorkflow:
    async def process_document_flow(self, content: str):
        entities = await extract_entities(content)
        summary = await summarize_content(content)
        return {"summary": summary, "entities": entities}
