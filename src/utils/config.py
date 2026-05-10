import os
from dotenv import load_dotenv

load_dotenv()

# API Keys
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
DATA_PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
VECTORSTORE_DIR = os.path.join(BASE_DIR, "vectorstore")
FAISS_INDEX_PATH = os.path.join(VECTORSTORE_DIR, "faiss_index")
LOGS_DIR = os.path.join(BASE_DIR, "logs")

# Scraper Settings
COLLEGE_URL = "https://www.example-college.edu"  # Placeholder
SCRAPE_DELAY = 1  # Seconds between requests

# Model Settings
EMBEDDING_MODEL = "models/embedding-001"
GENERATIVE_MODEL = "gemini-1.5-flash"

# RAG Settings
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 5
