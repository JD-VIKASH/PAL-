from bs4 import BeautifulSoup
import os
import json
from src.utils.config import DATA_RAW_DIR, DATA_PROCESSED_DIR
from src.utils.helpers import setup_logging, ensure_dir

logger = setup_logging("parser_announcements")

def parse_announcements(html):
    """Parses announcements from HTML."""
    soup = BeautifulSoup(html, "html.parser")
    announcements = []
    
    # Placeholder logic
    items = soup.find_all("div", class_="announcement-item")
    for item in items:
        title = item.find("h3").text.strip() if item.find("h3") else "No Title"
        date = item.find("span", class_="date").text.strip() if item.find("span", class_="date") else ""
        content = item.find("div", class_="content").text.strip() if item.find("div", class_="content") else ""
        announcements.append({
            "title": title,
            "date": date,
            "content": content
        })
    
    return announcements

def process_announcements():
    """Processes all raw HTML files for announcements."""
    html_dir = os.path.join(DATA_RAW_DIR, "html")
    output_dir = os.path.join(DATA_PROCESSED_DIR, "announcements")
    ensure_dir(output_dir)
    
    if not os.path.exists(html_dir):
        return

    for filename in os.listdir(html_dir):
        if filename.endswith(".html"):
            filepath = os.path.join(html_dir, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                html = f.read()
            
            data = parse_announcements(html)
            if data:
                output_path = os.path.join(output_dir, f"{os.path.splitext(filename)[0]}.json")
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=4)
                logger.info(f"Parsed announcements to {output_path}")

if __name__ == "__main__":
    process_announcements()
