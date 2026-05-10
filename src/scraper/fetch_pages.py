import requests
import logging
from pathlib import Path
from typing import Optional, Dict

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("InstitutionalDownloader")

# Configuration
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
}
TIMEOUT = 15  # Seconds
OUTPUT_DIR = Path("data/raw/html")

# Dictionary mapping department names to their URLs and desired filenames
DEPARTMENT_PAGES = {
    "Information Technology": {
        "url": "https://www.psnacet.edu.in/B-Tech-IT/About.php",
        "filename": "it_department.html"
    },
    "Civil Engineering": {
        "url": "https://www.psnacet.edu.in/BE-CV/Civil-Engineering-About.php",
        "filename": "civil_department.html"
    },
    "Electronics and Communication Engineering": {
        "url": "https://www.psnacet.edu.in/BE-ECE/Ece-About.php",
        "filename": "ece_department.html"
    },
    "Computer Science and Engineering": {
        "url": "https://www.psnacet.edu.in/BE-CSE/CSE-About.php",
        "filename": "cse_department.html"
    },
    "Electrical and Electronics Engineering": {
        "url": "https://www.psnacet.edu.in/BE-EEE/EEE-About.php",
        "filename": "eee_department.html"
    }
}

def fetch_page(url: str) -> Optional[str]:
    """
    Fetches the raw HTML content of a single webpage.
    """
    try:
        logger.info(f"Fetching: {url}")
        response = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
        
        logger.info(f"Response Code: {response.status_code}")
        response.raise_for_status()
        
        return response.text

    except requests.exceptions.Timeout:
        logger.error(f"Timeout occurred while fetching {url}")
    except requests.exceptions.HTTPError as http_err:
        logger.error(f"HTTP error occurred: {http_err}")
    except requests.exceptions.RequestException as req_err:
        logger.error(f"Request error: {req_err}")
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
    
    return None

def save_html(content: str, filename: str) -> bool:
    """
    Saves the HTML content locally to the data/raw/html/ directory.
    """
    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        file_path = OUTPUT_DIR / filename
        
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
            
        logger.info(f"Saved: {file_path}")
        return True

    except Exception as e:
        logger.error(f"Failed to save {filename}: {e}")
        return False

def fetch_multiple_pages(page_map: Dict[str, Dict[str, str]]):
    """
    Iterates through a mapping of pages, downloads them, and saves them locally.
    """
    logger.info(f"Starting multi-page download for {len(page_map)} departments...")
    
    success_count = 0
    failure_count = 0

    for dept_name, info in page_map.items():
        url = info["url"]
        filename = info["filename"]
        
        logger.info(f"Processing Department: {dept_name}")
        
        html_content = fetch_page(url)
        
        if html_content:
            if save_html(html_content, filename):
                success_count += 1
            else:
                failure_count += 1
        else:
            failure_count += 1
            
    logger.info("--- Download Summary ---")
    logger.info(f"Total Successful: {success_count}")
    logger.info(f"Total Failed: {failure_count}")
    logger.info("------------------------")

if __name__ == "__main__":
    # Execute the multi-page download pipeline
    fetch_multiple_pages(DEPARTMENT_PAGES)
