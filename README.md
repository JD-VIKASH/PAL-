<div align="center">

<h1>🎓 PAL — PSNA Institutional AI Assistant</h1>

<p><em>A production-grade, offline-first Retrieval-Augmented Generation (RAG) chatbot for PSNA College of Engineering & Technology</em></p>

<p>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Streamlit-1.x-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/FAISS-Vector%20Search-0080FF?style=for-the-badge&logo=meta&logoColor=white" alt="FAISS">
  <img src="https://img.shields.io/badge/FLAN--T5-NLP%20Engine-F9AB00?style=for-the-badge&logo=google&logoColor=white" alt="FLAN-T5">
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License">
</p>

</div>

---

## 📖 Overview

**PAL** (PSNA Automated Learning assistant) is a fully offline, hallucination-resistant AI chatbot built specifically for **PSNA College of Engineering & Technology**. It scrapes, indexes, and intelligently queries the college's institutional knowledge — covering departments, faculty, laboratories, infrastructure, and academic programs — and delivers grounded, source-attributed answers through a clean Streamlit chat interface.

Unlike cloud-dependent chatbots, PAL runs **entirely locally** using open-source models (FLAN-T5 + SentenceTransformers), making it cost-free to operate and privacy-preserving by design.

> **Try asking:** *"Who is the HOD of the IT department?"* or *"What labs are available in CSE?"*

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🔍 **Semantic Retrieval** | FAISS vector index with `all-MiniLM-L6-v2` embeddings for sub-second similarity search |
| 🤖 **Grounded Generation** | `google/flan-t5-base` with strict anti-hallucination prompting — refuses to answer if context is insufficient |
| 🕷️ **Institutional Web Scraper** | Custom scrapers for department pages, announcements, and faculty data from the PSNA website |
| 📄 **Semantic Chunking** | Section-aware chunking pipeline with YAML metadata extraction, paragraph-boundary splitting, and deduplication |
| 💬 **Streamlit Chat UI** | Persistent chat history, a clean academic theme, and smart spinner feedback |
| ⚡ **Cached Pipeline** | Models loaded once via `@st.cache_resource` — zero reload overhead after startup |
| 📊 **Source Attribution** | Every answer includes clickable source URLs back to the official PSNA college pages |

---

## 🏗️ Architecture

```
┌────────────────────────────────────────────────────────────┐
│                      User Query (Streamlit UI)             │
└─────────────────────────────┬──────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                       RAG Pipeline                          │
│                                                             │
│  ┌─────────────────┐       ┌──────────────────────────────┐ │
│  │ SemanticRetriever│──────▶│    ResponseGenerator         │ │
│  │                 │       │                              │ │
│  │  Query Embed    │       │  Prompt Builder              │ │
│  │  (MiniLM-L6-v2) │       │  (Anti-hallucination prompt) │ │
│  │       ▼         │       │         ▼                    │ │
│  │  FAISS Search   │       │  FLAN-T5 Inference           │ │
│  │  (Cosine Sim)   │       │  (Greedy decoding, T=0)      │ │
│  │       ▼         │       │         ▼                    │ │
│  │  Threshold      │       │  Source Attribution Footer   │ │
│  │  Filter (≥0.20) │       │                              │ │
│  └─────────────────┘       └──────────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────┐
│               Data Pipeline (One-Time Setup)                 │
│                                                              │
│   fetch_pages.py → parse_departments.py → chunking.py       │
│   (Web Scraper)     (Markdown Parser)     (Semantic Chunks)  │
│                           ▼                                  │
│              FAISS Index + Metadata JSON                     │
└──────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
PAL/
├── app.py                          # 🚀 Streamlit entry point
├── requirements.txt                # 📦 Python dependencies
├── .gitignore
│
├── src/
│   ├── scraper/
│   │   ├── fetch_pages.py          # HTTP fetcher (BeautifulSoup4)
│   │   ├── parse_departments.py    # Department page parser → Markdown
│   │   ├── parse_announcements.py  # Announcements parser
│   │   └── clean_text.py           # Text normalization utilities
│   │
│   ├── preprocessing/
│   │   └── chunking.py             # Semantic chunker with metadata extraction
│   │
│   ├── rag/
│   │   ├── pipeline.py             # RAGPipeline — unified orchestrator
│   │   ├── retriever.py            # SemanticRetriever (FAISS + MiniLM)
│   │   └── response_generator.py  # ResponseGenerator (FLAN-T5)
│   │
│   ├── vectorstore/                # FAISS index builder & manager
│   ├── ui/                         # Additional UI components
│   └── utils/
│       ├── helpers.py              # Logging, file utilities
│       └── config.py               # Centralized config & paths
│
├── data/
│   ├── raw/                        # Raw scraped HTML
│   ├── processed/
│   │   ├── departments/            # Parsed Markdown files (per department)
│   │   └── chunks/                 # Validated JSON chunk files
│   └── vectorstore/
│       ├── faiss_index/            # Binary FAISS index (.faiss)
│       └── metadata/               # Chunk metadata mapping (.json)
│
└── logs/                           # Runtime log files
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python **3.10+**
- `pip` package manager
- ~2 GB of free disk space (for ML models downloaded on first run)

### 1. Clone the Repository

```bash
git clone https://github.com/JD-VIKASH/PAL-.git
cd PAL-
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
pip install transformers torch sentencepiece sentence-transformers
```

### 4. Configure Environment (Optional)

Create a `.env` file in the project root if using the Google Generative AI integration:

```env
GOOGLE_API_KEY=your_google_api_key_here
```

---

## 🗄️ Data Pipeline (One-Time Setup)

> **Skip this section** if the `data/vectorstore/` directory is already populated.

Run the data pipeline in order to build the knowledge base from scratch:

```bash
# Step 1: Scrape institutional pages
python src/scraper/fetch_pages.py

# Step 2: Parse and convert to structured Markdown
python src/scraper/parse_departments.py

# Step 3: Generate semantic chunks
python src/preprocessing/chunking.py

# Step 4: Build the FAISS vector index
python src/vectorstore/build_index.py
```

Each step produces artifacts consumed by the next, culminating in the FAISS index and metadata JSON files in `data/vectorstore/`.

---

## 🚀 Running the Application

```bash
streamlit run app.py
```

Open your browser at **`http://localhost:8501`** to start chatting.

**Example queries to try:**
- *"Who is the HOD of IT department?"*
- *"What laboratories are available in CSE?"*
- *"Tell me about ECE facilities."*
- *"What is the mission of Civil Engineering?"*

---

## 🧪 Testing

Run the retriever and generator in standalone test mode:

```bash
# Test the semantic retriever
python src/rag/retriever.py

# Test the response generator
python src/rag/response_generator.py

# Interactive terminal chat (no UI)
python src/rag/pipeline.py
```

Test results are logged to `test_results.txt` and the `logs/` directory.

---

## 🧠 Technical Deep Dive

### Anti-Hallucination Design

The system is designed from the ground up to **refuse to guess**. If the retrieved context does not contain the answer, the model outputs the literal string `"I cannot answer this based on the context"` which the pipeline converts into a clean fallback message. This is enforced by:

1. **Similarity threshold filtering** — chunks with cosine similarity < 0.20 are discarded
2. **Strict prompting** — the FLAN-T5 model is given explicit instructions to only use the provided context
3. **Greedy decoding** (`do_sample=False`, `temperature=0`) — eliminates stochastic hallucination

### Vector Search

Embeddings are generated using `sentence-transformers/all-MiniLM-L6-v2` (384-dim, normalized). FAISS L2 distance is converted to cosine similarity via:

```
Cosine_Sim = 1 - (L2_dist / 2)
```

This is mathematically equivalent to cosine similarity for normalized vectors.

### Semantic Chunking

The chunker processes Markdown files with:
- **YAML frontmatter** extraction for department/URL metadata
- **`<!-- SECTION: Name -->`** markers for semantic boundary detection
- **Paragraph-boundary splitting** for chunks exceeding 1,500 characters
- **Deduplication** via content hashing and minimum length validation (≥30 chars)

---

## 📦 Dependencies

| Library | Purpose |
|---|---|
| `streamlit` | Web application framework |
| `faiss-cpu` | High-performance vector similarity search |
| `sentence-transformers` | `all-MiniLM-L6-v2` embedding model |
| `transformers` | `google/flan-t5-base` generation model |
| `torch` | PyTorch backend for inference |
| `beautifulsoup4` | HTML parsing for web scraper |
| `requests` | HTTP fetching |
| `numpy` | Vector operations |
| `python-dotenv` | Environment variable management |

---

## 🤝 Contributing

Contributions are welcome! Here's how to get started:

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature-name`
3. Commit your changes: `git commit -m 'feat: add your feature'`
4. Push to the branch: `git push origin feature/your-feature-name`
5. Open a Pull Request

Please ensure your code follows the existing structure and includes appropriate logging.

---

## 📝 License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Built with ❤️ for PSNA College of Engineering & Technology**

*Powered by open-source AI — no cloud costs, no data leaks, no compromises.*

</div>
