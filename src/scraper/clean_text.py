import re
import os
from src.utils.helpers import setup_logging

logger = setup_logging("text_cleaner")

def clean_text(text):
    """Cleans text content by removing extra whitespace and artifacts."""
    if not text:
        return ""
    
    # Remove HTML tags if any left
    text = re.sub(r'<[^>]+>', '', text)
    
    # Replace multiple newlines/spaces
    text = re.sub(r'\s+', ' ', text)
    
    # Remove special characters that might break things
    text = re.sub(r'[^\w\s\.,!?\-\(\)]', '', text)
    
    return text.strip()

def clean_file(filepath):
    """Reads a file, cleans its content, and returns it."""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
        return clean_text(content)
    except Exception as e:
        logger.error(f"Error cleaning file {filepath}: {e}")
        return ""
