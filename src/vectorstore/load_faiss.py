import faiss
import pickle
import os
import numpy as np
from src.utils.config import FAISS_INDEX_PATH
from src.utils.helpers import setup_logging

logger = setup_logging("vectorstore_loader")

class VectorStore:
    def __init__(self):
        self.index = None
        self.metadata = None
        self.load()

    def load(self):
        """Loads the FAISS index and metadata."""
        index_path = os.path.join(FAISS_INDEX_PATH, "index.faiss")
        metadata_path = os.path.join(FAISS_INDEX_PATH, "metadata.pkl")
        
        if os.path.exists(index_path) and os.path.exists(metadata_path):
            try:
                self.index = faiss.read_index(index_path)
                with open(metadata_path, "rb") as f:
                    self.metadata = pickle.load(f)
                logger.info("Successfully loaded vector store")
            except Exception as e:
                logger.error(f"Error loading vector store: {e}")
        else:
            logger.warning("Vector store files not found")

    def search(self, query_embedding, k=5):
        """Searches the index for the top k nearest neighbors."""
        if self.index is None:
            return []
        
        query_np = np.array([query_embedding]).astype('float32')
        distances, indices = self.index.search(query_np, k)
        
        results = []
        for i, idx in enumerate(indices[0]):
            if idx != -1 and idx < len(self.metadata):
                results.append({
                    "content": self.metadata[idx]["content"],
                    "metadata": self.metadata[idx].get("metadata", {}),
                    "distance": float(distances[0][i])
                })
        return results
