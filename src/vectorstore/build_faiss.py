import pathlib
import json
import logging
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# Constants relative to project root
PROJECT_ROOT = pathlib.Path(__file__).parent.parent.parent
INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "chunks"
VECTORSTORE_DIR = PROJECT_ROOT / "data" / "vectorstore"
FAISS_INDEX_DIR = VECTORSTORE_DIR / "faiss_index"
METADATA_DIR = VECTORSTORE_DIR / "metadata"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

def ensure_directories():
    FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

def load_chunks(input_dir: pathlib.Path) -> list:
    """Loads all semantic chunk JSON files and returns a unified list of chunk dictionaries."""
    if not input_dir.exists():
        logger.error(f"Input directory does not exist: {input_dir}")
        return []

    all_chunks = []
    files_processed = 0
    
    for file_path in input_dir.glob("*_chunks.json"):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                chunks = json.load(f)
                if isinstance(chunks, list):
                    all_chunks.extend(chunks)
                    files_processed += 1
                else:
                    logger.warning(f"File {file_path.name} did not contain a JSON list. Skipping.")
        except Exception as e:
            logger.error(f"Error loading {file_path.name}: {e}")
            
    logger.info(f"Loaded {len(all_chunks)} chunks from {files_processed} files.")
    return all_chunks

def prepare_documents(chunks: list) -> tuple:
    """Separates content from metadata. Excludes empty chunks."""
    texts = []
    metadata_list = []
    
    for chunk in chunks:
        content = chunk.get("content", "").strip()
        if not content:
            logger.warning(f"Skipping empty chunk: {chunk.get('chunk_id')}")
            continue
            
        texts.append(content)
        metadata_list.append(chunk)
        
    return texts, metadata_list

def generate_embeddings(texts: list, model_name: str) -> np.ndarray:
    """Generates embeddings using sentence-transformers."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        logger.error("sentence-transformers is not installed. Please run `pip install sentence-transformers`")
        raise
        
    logger.info(f"Loading embedding model: {model_name}...")
    model = SentenceTransformer(model_name)
    
    logger.info(f"Generating embeddings for {len(texts)} documents. This may take a moment...")
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    
    # Ensure float32 for FAISS compatibility
    embeddings = embeddings.astype('float32')
    return embeddings

def build_faiss_index(embeddings: np.ndarray):
    """Builds a FAISS IndexFlatL2."""
    try:
        import faiss
    except ImportError:
        logger.error("faiss is not installed. Please run `pip install faiss-cpu`")
        raise
        
    dimension = embeddings.shape[1]
    logger.info(f"Building FAISS IndexFlatL2 with dimension {dimension}...")
    
    # Using L2 distance. Because sentence-transformers produces normalized 
    # embeddings by default, L2 distance ranking is equivalent to Cosine Similarity.
    index = faiss.IndexFlatL2(dimension)
    
    # Add vectors to the index
    index.add(embeddings)
    
    logger.info(f"Index built. Total vectors in index: {index.ntotal}")
    return index

def save_faiss_index(index, output_path: pathlib.Path):
    """Saves the binary FAISS index."""
    import faiss
    faiss.write_index(index, str(output_path))
    logger.info(f"FAISS index saved to {output_path}")

def save_metadata(metadata: list, output_path: pathlib.Path):
    """Saves the metadata mapping."""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=4)
    logger.info(f"Metadata mapping saved to {output_path}")

def run_pipeline():
    logger.info("Starting Embedding Generation and FAISS Indexing Pipeline...")
    ensure_directories()
    
    # 1. Load Chunks
    chunks = load_chunks(INPUT_DIR)
    if not chunks:
        logger.error("No chunks found. Aborting pipeline.")
        return
        
    # 2. Prepare Documents
    texts, metadata_list = prepare_documents(chunks)
    if not texts:
        logger.error("No valid text documents extracted. Aborting pipeline.")
        return
        
    # 3. Generate Embeddings
    embeddings = generate_embeddings(texts, EMBEDDING_MODEL_NAME)
    
    # Validation: Dimension check
    if len(texts) != embeddings.shape[0]:
        logger.error("Mismatch between number of texts and embeddings generated.")
        return
        
    # 4. Build FAISS Index
    index = build_faiss_index(embeddings)
    
    # Validation: Alignment check
    if index.ntotal != len(metadata_list):
        logger.error("Mismatch between FAISS index size and metadata list size.")
        return
        
    # 5. Save Outputs
    index_path = FAISS_INDEX_DIR / "department_index.faiss"
    save_faiss_index(index, index_path)
    
    meta_path = METADATA_DIR / "department_metadata.json"
    save_metadata(metadata_list, meta_path)
    
    # Summary
    logger.info("--- Pipeline Summary ---")
    logger.info(f"Total Chunks Processed: {len(metadata_list)}")
    logger.info(f"Embedding Dimension: {embeddings.shape[1]}")
    logger.info("Outputs successfully generated and saved.")
    logger.info("------------------------")

if __name__ == "__main__":
    run_pipeline()
