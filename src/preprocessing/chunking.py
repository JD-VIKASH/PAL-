import pathlib
import re
import json
import logging
from typing import Dict, List, Any

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# Constants
PROJECT_ROOT = pathlib.Path(__file__).parent.parent.parent
INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "departments"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "chunks"
MAX_CHUNK_CHARS = 1500

def load_markdown(file_path: pathlib.Path) -> str:
    """Loads the markdown file content."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        logger.error(f"Error loading {file_path}: {e}")
        return ""

def extract_metadata(text: str) -> tuple[Dict[str, str], str]:
    """
    Extracts the YAML metadata block and returns it as a dict, 
    along with the remaining text.
    """
    metadata = {}
    remaining_text = text
    
    # Match the metadata block: --- \n ... \n ---
    pattern = r"^---\s*\n(.*?)\n---\s*\n"
    match = re.search(pattern, text, re.DOTALL)
    
    if match:
        meta_str = match.group(1)
        remaining_text = text[match.end():]
        
        # Parse simple YAML-style string
        for line in meta_str.split('\n'):
            if ':' in line:
                key, val = line.split(':', 1)
                metadata[key.strip()] = val.strip()
                
    return metadata, remaining_text

def identify_sections(text: str) -> List[Dict[str, str]]:
    """
    Identifies semantic sections marked by <!-- SECTION: name -->.
    Returns a list of dictionaries with 'section' and 'content'.
    """
    sections = []
    
    # Split by section markers
    # Pattern looks for <!-- SECTION: Name -->
    # Using re.split to keep the section name
    pattern = r"<!-- SECTION:\s*(.*?)\s*-->"
    parts = re.split(pattern, text)
    
    # parts[0] is text before the first section (e.g. the main heading)
    # Even elements are text, odd elements are section names
    for i in range(1, len(parts), 2):
        section_name = parts[i].strip()
        # Clean up the content (remove the ## Heading that usually follows)
        content = parts[i+1].strip()
        
        # Remove the heading from the content if it matches the section name
        content = re.sub(f"^##\\s*{re.escape(section_name)}\\s*\n", "", content).strip()
        
        sections.append({
            "section": section_name,
            "content": content
        })
        
    return sections

def create_semantic_chunks(metadata: Dict[str, str], sections: List[Dict[str, str]], dept_key: str) -> List[Dict[str, Any]]:
    """
    Creates chunks from the identified sections.
    Splits long sections at paragraph boundaries if they exceed MAX_CHUNK_CHARS.
    """
    chunks = []
    chunk_index = 1
    
    for sec in sections:
        section_name = sec["section"]
        content = sec["content"]
        
        if not content:
            continue
            
        # If the content is within limits, make it a single chunk
        if len(content) <= MAX_CHUNK_CHARS:
            chunks.append(_build_chunk(metadata, section_name, content, dept_key, chunk_index))
            chunk_index += 1
        else:
            # Split by paragraph
            paragraphs = re.split(r'\n\n+', content)
            current_chunk_text = ""
            
            for para in paragraphs:
                para = para.strip()
                if not para:
                    continue
                    
                # If adding this paragraph exceeds the limit, yield the current chunk
                if len(current_chunk_text) + len(para) > MAX_CHUNK_CHARS and current_chunk_text:
                    chunks.append(_build_chunk(metadata, section_name, current_chunk_text, dept_key, chunk_index))
                    chunk_index += 1
                    current_chunk_text = para
                else:
                    if current_chunk_text:
                        current_chunk_text += "\n\n" + para
                    else:
                        current_chunk_text = para
                        
            # Add any remaining text
            if current_chunk_text:
                chunks.append(_build_chunk(metadata, section_name, current_chunk_text, dept_key, chunk_index))
                chunk_index += 1
                
    return chunks

def _build_chunk(metadata: Dict[str, str], section: str, content: str, dept_key: str, index: int) -> Dict[str, Any]:
    """Helper to build a chunk dictionary with full metadata."""
    chunk = metadata.copy()
    chunk["chunk_id"] = f"{dept_key}_{section.lower().replace(' ', '_')}_{index}"
    chunk["section"] = section
    chunk["content"] = content
    return chunk

def validate_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Validates chunks: minimum length, duplicate prevention, empty check.
    """
    valid_chunks = []
    seen_content = set()
    
    for chunk in chunks:
        content = chunk.get("content", "").strip()
        
        # 1. Empty chunk check
        if not content:
            logger.debug(f"Removed empty chunk: {chunk.get('chunk_id')}")
            continue
            
        # 2. Minimum length check
        if len(content) < 30:
            logger.debug(f"Removed overly small chunk: {chunk.get('chunk_id')} ({len(content)} chars)")
            continue
            
        # 3. Duplicate prevention (hashing content)
        content_hash = hash(content)
        if content_hash in seen_content:
            logger.warning(f"Removed duplicate chunk content: {chunk.get('chunk_id')}")
            continue
            
        seen_content.add(content_hash)
        
        # 4. Malformed metadata detection
        if not chunk.get("department") or not chunk.get("section"):
            logger.warning(f"Removed chunk with missing core metadata: {chunk.get('chunk_id')}")
            continue
            
        valid_chunks.append(chunk)
        
    return valid_chunks

def save_chunks(output_path: pathlib.Path, chunks: List[Dict[str, Any]]):
    """Saves chunks to a JSON file."""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, indent=4)

def process_all_files(input_dir: pathlib.Path, output_dir: pathlib.Path):
    """Main function to process all markdown files into semantic chunks."""
    if not input_dir.exists():
        logger.error(f"Input directory does not exist: {input_dir}")
        return
        
    output_dir.mkdir(parents=True, exist_ok=True)
    
    total_files = 0
    total_chunks = 0
    
    for md_path in input_dir.glob("*_department.md"):
        logger.info(f"Processing file: {md_path.name}")
        dept_key = md_path.stem.split('_')[0]
        
        # 1. Load Markdown
        text = load_markdown(md_path)
        if not text:
            continue
            
        # 2. Extract Metadata
        metadata, remaining_text = extract_metadata(text)
        if not metadata:
            logger.warning(f"No metadata found in {md_path.name}. Skipping.")
            continue
            
        # 3. Identify Sections
        sections = identify_sections(remaining_text)
        
        # 4. Create Semantic Chunks
        raw_chunks = create_semantic_chunks(metadata, sections, dept_key)
        
        # 5. Validate Chunks
        valid_chunks = validate_chunks(raw_chunks)
        
        # 6. Save Chunks
        out_path = output_dir / f"{dept_key}_department_chunks.json"
        save_chunks(out_path, valid_chunks)
        
        logger.info(f"Saved {len(valid_chunks)} chunks to {out_path.name}")
        total_files += 1
        total_chunks += len(valid_chunks)
        
        # Print Preview
        if valid_chunks:
            logger.info(f"--- Preview Chunk from {dept_key} ---")
            preview = valid_chunks[0]
            print(json.dumps(preview, indent=2))
            print("...\n" + "-"*40)
            
    logger.info(f"Successfully processed {total_files} files, generating {total_chunks} total chunks.")

if __name__ == "__main__":
    logger.info("Starting Semantic Chunking Generation...")
    process_all_files(INPUT_DIR, OUTPUT_DIR)
