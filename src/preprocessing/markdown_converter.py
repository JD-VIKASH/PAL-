import pathlib
import re
import logging
import json
from typing import Dict, List, Tuple

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# Constants
INPUT_DIR = pathlib.Path("data/processed/departments")
OUTPUT_DIR = pathlib.Path("data/processed/departments")

DEPARTMENT_URLS = {
    "it": "https://www.psnacet.edu.in/B-Tech-IT/About.php",
    "civil": "https://www.psnacet.edu.in/civil/about.php",
    "ece": "https://www.psnacet.edu.in/ece/about.php",
    "cse": "https://www.psnacet.edu.in/cse/about.php",
    "eee": "https://www.psnacet.edu.in/eee/about.php",
}

DEPARTMENT_NAMES = {
    "it": "Information Technology",
    "civil": "Civil Engineering",
    "ece": "Electronics and Communication Engineering",
    "cse": "Computer Science and Engineering",
    "eee": "Electrical and Electronics Engineering",
}

def load_clean_text(file_path: pathlib.Path) -> str:
    """Loads the clean text content from a file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        logger.error(f"Error loading {file_path}: {e}")
        return ""

def identify_sections(text: str) -> Dict[str, str]:
    """
    Identifies sections based on '### Section Name ###' or '### Section Name : ###'.
    Returns a dictionary of section names and their content.
    """
    sections = {}
    
    # Split text by headers (e.g., "### About Department : ###" or "### Vision : ###")
    # Using regex to split. The pattern captures the header name in group 1.
    pattern = r"###\s*(.*?)\s*###"
    parts = re.split(pattern, text)
    
    if len(parts) == 1:
        # No headers found
        sections["General"] = text.strip()
        return sections
    
    # parts[0] is text before the first header (usually empty)
    for i in range(1, len(parts), 2):
        raw_header = parts[i].strip()
        # Remove trailing colon if it exists
        if raw_header.endswith(":"):
            raw_header = raw_header[:-1].strip()
            
        content = parts[i+1].strip() if i+1 < len(parts) else ""
        sections[raw_header] = content
        
    return sections

def normalize_section_names(raw_header: str) -> str:
    """
    Normalizes variations in section names into standard headings.
    """
    header_lower = raw_header.lower()
    
    # Normalization mapping
    if "vision" in header_lower:
        return "Vision"
    elif "mission" in header_lower:
        return "Mission"
    elif "about" in header_lower:
        return "About"
    elif "faculty" in header_lower:
        return "Faculty Information"
    elif "program" in header_lower or "course" in header_lower:
        return "Programs Offered"
    elif "laborator" in header_lower or "lab" in header_lower:
        return "Laboratories"
    elif "facilit" in header_lower:
        return "Facilities"
    elif "achieve" in header_lower:
        return "Achievements"
    elif "infrastructure" in header_lower:
        return "Infrastructure"
    elif "peo" in header_lower or "po" in header_lower or "program educational objective" in header_lower:
        return "Program Educational Objectives"
    
    # Capitalize each word as fallback
    return " ".join(word.capitalize() for word in raw_header.split())

def validate_section(header: str, content: str) -> bool:
    """
    Validates a section. Returns True if valid, False to filter out.
    """
    # 1. Minimum content length
    if len(content) < 20:
        logger.debug(f"Filtered out section '{header}': Content too short ({len(content)} chars)")
        return False
        
    # 2. Filter out noisy navigation-like sections
    # e.g., "- Home\n- B.Tech - Information Technology"
    lines = content.split('\n')
    nav_lines = [line for line in lines if line.strip().startswith("-")]
    if len(nav_lines) > 0 and len(nav_lines) == len([line for line in lines if line.strip()]):
        # All lines are list items, usually indicative of a menu fragment
        logger.debug(f"Filtered out section '{header}': Appears to be a menu fragment")
        return False
        
    return True

def generate_metadata(department_key: str, section_names: List[str]) -> Tuple[str, Dict]:
    """
    Generates the YAML-style metadata string and the JSON metadata dictionary.
    """
    dept_name = DEPARTMENT_NAMES.get(department_key, department_key.upper())
    source_url = DEPARTMENT_URLS.get(department_key, "https://www.psnacet.edu.in/")
    
    meta_dict = {
        "department": dept_name,
        "source": "PSNA College Website",
        "document_type": "department_information",
        "source_url": source_url,
        "sections": section_names
    }
    
    yaml_str = f"""---
department: {meta_dict['department']}
source: {meta_dict['source']}
document_type: {meta_dict['document_type']}
source_url: {meta_dict['source_url']}
---
"""
    return yaml_str, meta_dict

def format_markdown(department_name: str, metadata_str: str, sections: Dict[str, str]) -> str:
    """
    Formats the validated sections into a structured Markdown string.
    """
    md_lines = []
    md_lines.append(metadata_str)
    md_lines.append(f"# {department_name}\n")
    
    for header, content in sections.items():
        # Add semantic chunking marker
        md_lines.append(f"<!-- SECTION: {header} -->")
        md_lines.append(f"## {header}\n")
        
        # Basic cleanup of invalid whitespace patterns
        cleaned_content = re.sub(r'\n{3,}', '\n\n', content)
        md_lines.append(f"{cleaned_content}\n")
        
    return "\n".join(md_lines)

def validate_markdown(markdown_content: str) -> bool:
    """
    Performs validation on the final markdown content.
    """
    if len(markdown_content) < 100:
        logger.warning("Markdown generation resulted in too little content.")
        return False
        
    # Check for malformed headers (e.g. # # or empty headers)
    if re.search(r'^##\s*$', markdown_content, re.MULTILINE):
        logger.warning("Markdown contains empty headers.")
        return False
        
    return True

def process_all_departments(input_dir: pathlib.Path, output_dir: pathlib.Path):
    """
    Main function to process all clean department text files.
    """
    if not input_dir.exists():
        logger.error(f"Input directory does not exist: {input_dir}")
        return
        
    output_dir.mkdir(parents=True, exist_ok=True)
    
    files_processed = 0
    
    for file_path in input_dir.glob("*_clean.txt"):
        logger.info(f"Processing file: {file_path.name}")
        
        # Extract dept key (e.g., 'it', 'civil')
        dept_key = file_path.stem.split('_')[0]
        dept_name = DEPARTMENT_NAMES.get(dept_key, dept_key.capitalize())
        
        # Load
        text = load_clean_text(file_path)
        if not text:
            continue
            
        # Identify
        raw_sections = identify_sections(text)
        
        # Normalize and Validate
        normalized_sections = {}
        for raw_header, content in raw_sections.items():
            norm_header = normalize_section_names(raw_header)
            
            if validate_section(norm_header, content):
                # Handle duplicates (e.g., multiple "About" sections getting merged)
                if norm_header in normalized_sections:
                    logger.info(f"Merging duplicate section: {norm_header}")
                    normalized_sections[norm_header] += f"\n\n{content}"
                else:
                    normalized_sections[norm_header] = content
                    
        section_names = list(normalized_sections.keys())
        
        # Generate Metadata
        yaml_meta, json_meta = generate_metadata(dept_key, section_names)
        
        # Format Markdown
        md_content = format_markdown(dept_name, yaml_meta, normalized_sections)
        
        # Validate Markdown
        if validate_markdown(md_content):
            # Save files
            md_path = output_dir / f"{dept_key}_department.md"
            json_path = output_dir / f"{dept_key}_department_metadata.json"
            
            # Save MD
            with open(md_path, 'w', encoding='utf-8') as f:
                f.write(md_content)
            logger.info(f"Saved Markdown to {md_path}")
            
            # Save JSON
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(json_meta, f, indent=4)
            logger.info(f"Saved Metadata JSON to {json_path}")
            
            # Print Preview
            logger.info(f"--- Preview of {dept_key}_department.md ---")
            preview_lines = md_content.split('\n')[:15]
            print("\n".join(preview_lines))
            print("...\n" + "-"*40)
            
            files_processed += 1
        else:
            logger.error(f"Validation failed for {file_path.name}")

    logger.info(f"Successfully processed {files_processed} files.")

if __name__ == "__main__":
    logger.info("Starting Markdown Generation...")
    process_all_departments(INPUT_DIR, OUTPUT_DIR)
