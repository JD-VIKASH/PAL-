import logging
import sys
import pathlib

# Ensure we can import from src even if run from different directories
PROJECT_ROOT = pathlib.Path(__file__).parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.rag.retriever import SemanticRetriever
from src.rag.response_generator import ResponseGenerator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

class RAGPipeline:
    """
    Unified orchestrator for the RAG system.
    Connects Semantic FAISS Retrieval to Grounded FLAN-T5 Generation.
    """
    
    def __init__(self, top_k: int = 3, similarity_threshold: float = 0.20):
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        
        self.retriever = None
        self.generator = None
        self._is_initialized = False
        
    def initialize_pipeline(self):
        """Loads all heavy ML models into memory."""
        if self._is_initialized:
            return
            
        logger.info("Initializing complete RAG Pipeline...")
        self.retriever = SemanticRetriever()
        self.generator = ResponseGenerator()
        self._is_initialized = True
        logger.info("RAG Pipeline initialized successfully.")

    def retrieve_context(self, query: str) -> list:
        """Retrieves and validates chunks based on similarity threshold."""
        logger.info(f"Retrieving context for query: '{query}'")
        raw_chunks = self.retriever.semantic_search(query, top_k=self.top_k)
        
        valid_chunks = []
        for chunk in raw_chunks:
            if chunk['score'] >= self.similarity_threshold:
                valid_chunks.append(chunk)
            else:
                logger.debug(f"Discarded chunk below threshold (Score: {chunk['score']})")
                
        return valid_chunks

    def process_query(self, query: str) -> dict:
        """
        Main orchestration flow:
        1. Validate query
        2. Retrieve and threshold filter
        3. Generate response
        4. Package results
        """
        if not self._is_initialized:
            self.initialize_pipeline()
            
        result = {
            "query": query,
            "answer": "Sorry, I could not find relevant information in the institutional knowledge base.",
            "retrieved_chunks": [],
            "status": "failed"
        }
        
        if not query or not query.strip():
            result["answer"] = "Please provide a valid question."
            return result
            
        try:
            # 1. Retrieve
            chunks = self.retrieve_context(query)
            result["retrieved_chunks"] = chunks
            
            # 2. Threshold Check
            if not chunks:
                logger.warning("No context met the similarity threshold. Triggering strict fallback.")
                result["status"] = "fallback_no_context"
                return result
                
            # 3. Generate
            raw_answer = self.generator.generate_response(query, chunks)
            
            # 4. Format
            final_answer = self.generator.format_response(raw_answer, chunks)
            
            result["answer"] = final_answer
            result["status"] = "success"
            logger.info("Response generated successfully.")
            
        except Exception as e:
            logger.error(f"Pipeline execution failed: {e}")
            result["answer"] = "An internal error occurred while processing your request."
            
        return result

def main():
    """Interactive terminal testing mode."""
    pipeline = RAGPipeline()
    pipeline.initialize_pipeline()
    
    print("\n" + "="*50)
    print("Intelligent College Chatbot - Terminal Interface")
    print("Type 'quit' or 'exit' to stop.")
    print("="*50 + "\n")
    
    while True:
        try:
            query = input("Ask a question: ")
            if query.lower() in ['quit', 'exit']:
                break
                
            print("\nThinking...")
            result = pipeline.process_query(query)
            
            print("\n--- RESPONSE ---")
            print(result["answer"])
            print("-" * 16 + "\n")
            
        except KeyboardInterrupt:
            break

if __name__ == "__main__":
    main()
