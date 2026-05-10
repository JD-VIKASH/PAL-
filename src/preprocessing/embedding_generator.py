import google.generativeai as genai
from src.utils.config import GOOGLE_API_KEY, EMBEDDING_MODEL
from src.utils.helpers import setup_logging

logger = setup_logging("embedding_gen")

if GOOGLE_API_KEY:
    genai.configure(api_key=GOOGLE_API_KEY)

def generate_embeddings(text_list):
    """Generates embeddings for a list of strings using Google Generative AI."""
    if not GOOGLE_API_KEY:
        logger.error("GOOGLE_API_KEY not set")
        return []
    
    try:
        # Note: Depending on the library version, the call might differ slightly
        result = genai.embed_content(
            model=EMBEDDING_MODEL,
            content=text_list,
            task_type="retrieval_document"
        )
        return result['embedding']
    except Exception as e:
        logger.error(f"Error generating embeddings: {e}")
        return []

def get_single_embedding(text):
    """Generates a single embedding for a query."""
    if not GOOGLE_API_KEY:
        return []
    
    try:
        result = genai.embed_content(
            model=EMBEDDING_MODEL,
            content=text,
            task_type="retrieval_query"
        )
        return result['embedding']
    except Exception as e:
        logger.error(f"Error generating query embedding: {e}")
        return []
