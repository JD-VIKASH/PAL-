import pathlib
import json
import logging
import numpy as np
import faiss
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# Constants relative to project root
PROJECT_ROOT = pathlib.Path(__file__).parent.parent.parent
VECTORSTORE_DIR = PROJECT_ROOT / "data" / "vectorstore"
FAISS_INDEX_PATH = VECTORSTORE_DIR / "faiss_index" / "department_index.faiss"
METADATA_PATH = VECTORSTORE_DIR / "metadata" / "department_metadata.json"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

class SemanticRetriever:
    """
    A professional semantic retriever that maps user queries to institutional 
    knowledge chunks using a FAISS vector index.
    """
    
    def __init__(self, index_path: str = str(FAISS_INDEX_PATH), 
                 metadata_path: str = str(METADATA_PATH), 
                 model_name: str = EMBEDDING_MODEL_NAME):
        
        self.index_path = pathlib.Path(index_path)
        self.metadata_path = pathlib.Path(metadata_path)
        self.model_name = model_name
        
        self.index = None
        self.metadata = []
        self.model = None
        
        self._initialize()

    def _initialize(self):
        """Loads all required components for the retriever."""
        self.load_metadata()
        self.load_faiss_index()
        self.load_embedding_model()
        self._validate_alignment()

    def load_metadata(self):
        """Loads the metadata mapping file."""
        if not self.metadata_path.exists():
            logger.error(f"Metadata file not found: {self.metadata_path}")
            raise FileNotFoundError(f"Missing metadata file: {self.metadata_path}")
            
        with open(self.metadata_path, 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)
        logger.info(f"Loaded metadata mapping for {len(self.metadata)} chunks.")

    def load_faiss_index(self):
        """Loads the binary FAISS index."""
        if not self.index_path.exists():
            logger.error(f"FAISS index not found: {self.index_path}")
            raise FileNotFoundError(f"Missing FAISS index: {self.index_path}")
            
        self.index = faiss.read_index(str(self.index_path))
        logger.info(f"Loaded FAISS index with {self.index.ntotal} vectors.")

    def load_embedding_model(self):
        """Loads the SentenceTransformer embedding model."""
        logger.info(f"Loading embedding model: {self.model_name}...")
        self.model = SentenceTransformer(self.model_name)
        logger.info("Embedding model loaded successfully.")

    def _validate_alignment(self):
        """Ensures the number of vectors matches the number of metadata entries."""
        if self.index.ntotal != len(self.metadata):
            logger.error("CRITICAL: FAISS index size does not match metadata mapping size!")
            raise ValueError("Index and Metadata misalignment.")

    def embed_query(self, query: str) -> np.ndarray:
        """Converts a text query into an embedding vector."""
        if not query or not query.strip():
            logger.warning("Empty query provided.")
            return None
            
        # Generate embedding and reshape for FAISS
        embedding = self.model.encode(query, convert_to_numpy=True)
        # SentenceTransformers produce normalized vectors.
        # Ensure float32 and shape (1, d)
        embedding = embedding.astype('float32').reshape(1, -1)
        return embedding

    def semantic_search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Executes a similarity search against the FAISS index and returns 
        structured results with metadata.
        """
        query_vector = self.embed_query(query)
        if query_vector is None:
            return []
            
        # Perform FAISS search
        # D contains the distances (L2), I contains the vector indices
        distances, indices = self.index.search(query_vector, top_k)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                # FAISS returns -1 if there are not enough items in the index
                continue
                
            # Convert L2 distance to Cosine Similarity score
            # Valid only because vectors are normalized by sentence-transformers
            # L2_dist = 2 - 2 * Cosine_Sim  =>  Cosine_Sim = 1 - (L2_dist / 2)
            cosine_similarity = 1.0 - (float(dist) / 2.0)
            
            # Fetch metadata
            chunk_metadata = self.metadata[idx]
            
            # Structure result
            result = {
                "department": chunk_metadata.get("department", "Unknown"),
                "section": chunk_metadata.get("section", "General"),
                "content": chunk_metadata.get("content", ""),
                "score": round(cosine_similarity, 4),
                "source_url": chunk_metadata.get("source_url", ""),
                "chunk_id": chunk_metadata.get("chunk_id", f"idx_{idx}")
            }
            results.append(result)
            
        return results

    def format_results(self, query: str, results: List[Dict[str, Any]]):
        """Prints the retrieved chunks cleanly for debugging."""
        print(f"\n{'='*50}")
        print(f"QUERY: '{query}'")
        print(f"RESULTS RETRIEVED: {len(results)}")
        print(f"{'='*50}")
        
        for i, res in enumerate(results, 1):
            print(f"\n--- Result #{i} | Score: {res['score']} ---")
            print(f"Department : {res['department']}")
            print(f"Section    : {res['section']}")
            print(f"Source     : {res['source_url']}")
            print("-" * 30)
            
            content = res['content']
            # Truncate content for cleaner output if it's too long
            display_content = content[:300] + "..." if len(content) > 300 else content
            print(f"{display_content}")
            print("-" * 50)


def main():
    logger.info("Initializing Semantic Retriever...")
    try:
        retriever = SemanticRetriever()
    except Exception as e:
        logger.error(f"Initialization failed: {e}")
        return

    # Test Queries requested by user
    test_queries = [
        "Who is the HOD of IT department?",
        "What labs are available in CSE?",
        "Tell me about Civil Engineering infrastructure.",
        "What are the facilities in ECE department?"
    ]
    
    for query in test_queries:
        # Retrieve top 3
        results = retriever.semantic_search(query, top_k=3)
        retriever.format_results(query, results)

if __name__ == "__main__":
    main()
