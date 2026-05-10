# 🎓 College AI Chatbot Assistant

A modular RAG-based chatbot designed to provide intelligent assistance for college websites. It includes a web scraper, text preprocessing, FAISS-based vector storage, and a Streamlit user interface.

## 🚀 Features

- **Web Scraper**: Fetches and parses department info, announcements, and resources.
- **RAG Pipeline**: Uses Google Gemini for high-quality embeddings and response generation.
- **Vector Store**: Fast semantic search using FAISS.
- **Modern UI**: Interactive chat interface built with Streamlit.

## 🛠️ Project Structure

```
college_chatbot/
├── app.py                  # Main entry point
├── requirements.txt        # Dependencies
├── data/                   # Raw and processed data
├── src/
│   ├── scraper/            # Web scraping logic
│   ├── preprocessing/      # Chunking and embeddings
│   ├── vectorstore/        # FAISS index management
│   ├── rag/                # Retrieval and generation
│   ├── ui/                 # Streamlit interface
│   └── utils/              # Config and helpers
└── vectorstore/            # Stored indices
```

## ⚙️ Setup

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd college_chatbot
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure API Key**:
   Create a `.env` file in the root directory and add your Google API Key:
   ```env
   GOOGLE_API_KEY=your_api_key_here
   ```

4. **Run the Scraper** (Optional - if you have URLs to scrape):
   Update `src/utils/config.py` with your college URL and run:
   ```bash
   python src/scraper/fetch_pages.py
   python src/scraper/parse_departments.py
   ```

5. **Run the App**:
   ```bash
   streamlit run app.py
   ```

## 📝 License
MIT
