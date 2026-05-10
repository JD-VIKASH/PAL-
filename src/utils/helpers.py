import os
import logging
from datetime import datetime
from src.utils.config import LOGS_DIR

def setup_logging(name="scraper"):
    """Sets up logging for the project."""
    if not os.path.exists(LOGS_DIR):
        os.makedirs(LOGS_DIR)
    
    log_file = os.path.join(LOGS_DIR, f"{name}_logs.txt")
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(name)

def get_timestamp():
    """Returns current timestamp as string."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def ensure_dir(path):
    """Ensures a directory exists."""
    if not os.path.exists(path):
        os.makedirs(path)
        return True
    return False

def list_files(directory, extensions=None):
    """Lists files in a directory with specific extensions."""
    files = []
    for root, _, filenames in os.walk(directory):
        for filename in filenames:
            if extensions is None or any(filename.endswith(ext) for ext in extensions):
                files.append(os.path.join(root, filename))
    return files
