import re
import logging
from pathlib import Path
from bs4 import BeautifulSoup
from typing import Optional

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("DepartmentParser")

# Configuration
INPUT_DIR = Path("data/raw/html")
OUTPUT_DIR = Path("data/processed/departments")

# List of files to process
FILES_TO_PROCESS = [
    "it_department.html",
    "civil_department.html",
    "ece_department.html",
    "cse_department.html",
    "eee_department.html"
]

def load_html(file_path: Path) -> Optional[str]:
    """Loads HTML content from a local file."""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        logger.error(f"Failed to load {file_path}: {e}")
        return None

def clean_text(text: str) -> str:
    """
    Cleans and normalizes text for AI readiness.
    - Removes extra whitespace
    - Fixes broken line patterns
    - Preserves basic paragraph structure
    """
    if not text:
        return ""
    
    # Remove multiple newlines and spaces
    text = re.sub(r'\n\s*\n', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    
    # Remove leading/trailing whitespace per line
    lines = [line.strip() for line in text.splitlines()]
    
    # Rejoin lines
    text = '\n'.join(line for line in lines if line)
    
    return text.strip()

def extract_department_content(html: str) -> str:
    """
    Extracts meaningful academic content from department HTML.
    Targets headings, paragraphs, lists, and specific content containers.
    """
    soup = BeautifulSoup(html, "html.parser")
    
    # Remove noise elements
    for element in soup(["script", "style", "nav", "footer", "header", "aside"]):
        element.decompose()
        
    # Target the main content area
    main_content = soup.find("div", {"role": "main"}) or soup.find("div", class_="main")
    
    if not main_content:
        # Fallback to body if main role not found
        main_content = soup.find("body")
        
    extracted_data = []
    
    # Target relevant tags: h1-h5, p, li
    relevant_tags = main_content.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'p', 'li'])
    
    for tag in relevant_tags:
        text = tag.get_text(strip=True)
        if text:
            # Add structure markers based on tag type
            if tag.name.startswith('h'):
                extracted_data.append(f"\n\n### {text} ###\n")
            elif tag.name == 'li':
                extracted_data.append(f"- {text}")
            else:
                extracted_data.append(text)
                
    full_text = "\n".join(extracted_data)
    return clean_text(full_text)

def save_clean_text(content: str, filename: str) -> bool:
    """Saves the cleaned text to the processed directory."""
    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = OUTPUT_DIR / filename
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(content)
            
        logger.info(f"Successfully parsed and saved: {output_path} (Size: {len(content)} chars)")
        return True
    except Exception as e:
        logger.error(f"Failed to save {filename}: {e}")
        return False

def run_parser():
    """Orchestrates the parsing pipeline for all department files."""
    logger.info("Starting Department Content Parser...")
    
    for html_file in FILES_TO_PROCESS:
        input_path = INPUT_DIR / html_file
        output_filename = html_file.replace(".html", "_clean.txt")
        
        logger.info(f"Parsing: {html_file}")
        
        html_content = load_html(input_path)
        if not html_content:
            continue
            
        clean_content = extract_department_content(html_content)
        
        if clean_content:
            # Print preview snippet
            preview = clean_content[:200].replace('\n', ' ')
            print(f"\n--- Preview for {html_file} ---\n{preview}...\n")
            
            save_clean_text(clean_content, output_filename)
        else:
            logger.warning(f"No meaningful content extracted from {html_file}")

if __name__ == "__main__":
    run_parser()
