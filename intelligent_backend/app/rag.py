import numpy as np
from typing import List, Dict, Optional
import logging
import re

# Setup Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGPipeline:
    """
    RAG Pipeline with Smart Word-Based Chunking and Keyword Search.
    """
    def __init__(self, dimension: int = 768):
        self.metadata_store: List[Dict] = []

    def chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """
        Splits text into chunks without cutting words in half.
        """
        words = text.split()
        chunks = []
        # Estimate words per chunk (avg 6 chars per word)
        words_per_chunk = chunk_size // 6
        overlap_words = overlap // 6
        
        for i in range(0, len(words), words_per_chunk - overlap_words):
            chunk_words = words[i:i + words_per_chunk]
            chunks.append(" ".join(chunk_words))
        return chunks

    def add_documents(self, texts: List[str], embeddings: any, doc_id: int):
        """
        Stores text chunks for keyword searching.
        """
        for text in texts:
            self.metadata_store.append({"doc_id": doc_id, "text": text})
        logger.info(f"Stored {len(texts)} smart chunks for Doc ID {doc_id}.")

    def search(self, query_text: str, top_k: int = 3, doc_id: Optional[int] = None) -> List[str]:
        """
        Keyword-based retrieval logic.
        """
        results = []
        # Clean query
        query_words = re.findall(r'\w+', query_text.lower())
        
        scored_chunks = []
        for chunk in self.metadata_store:
            if doc_id is not None and chunk["doc_id"] != doc_id:
                continue
                
            chunk_text_lower = chunk["text"].lower()
            score = sum(1 for word in query_words if word in chunk_text_lower)
            
            if score > 0:
                scored_chunks.append((score, chunk["text"]))
        
        # Sort by most matches
        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        return [c[1] for c in scored_chunks[:top_k]]

# Global RAG Instance
rag_engine = RAGPipeline()
