import streamlit as st
import logging
import time
import sys
import pathlib

# Ensure we can import from src
PROJECT_ROOT = pathlib.Path(__file__).parent
sys.path.append(str(PROJECT_ROOT))

from src.rag.pipeline import RAGPipeline

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- PAGE CONFIG & STYLING ---
st.set_page_config(
    page_title="Institutional Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for SaaS-style clean look
st.markdown("""
<style>
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Improve chat message spacing */
    .stChatMessage {
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    
    /* Academic Theme Colors */
    h1 {
        color: #1E3A8A;
        font-family: 'Inter', sans-serif;
    }
</style>
""", unsafe_allow_html=True)


# --- CACHED PIPELINE INITIALIZATION ---
# This is absolutely critical for performance. It ensures the 250M parameter
# FLAN-T5 model and FAISS indexes are loaded exactly once per server startup.
@st.cache_resource(show_spinner=False)
def load_pipeline():
    logger.info("Initializing cached RAG Pipeline for Streamlit...")
    pipeline = RAGPipeline(top_k=3, similarity_threshold=0.20)
    pipeline.initialize_pipeline()
    return pipeline

# --- SESSION STATE INITIALIZATION ---
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I am your Intelligent College Chatbot. I can answer questions about departments, infrastructure, and academics. How can I help you today?"}
    ]

# --- SIDEBAR ---
with st.sidebar:
    st.title("🎓 Smart Assistant")
    st.markdown("""
    Welcome to the Intelligent College Chatbot! 
    This assistant is powered by an advanced Retrieval-Augmented Generation (RAG) system.
    
    It searches institutional knowledge and synthesizes accurate, grounded answers.
    """)
    
    st.markdown("### Try asking:")
    st.info('"Who is the HOD of IT department?"')
    st.info('"What laboratories are available in CSE?"')
    st.info('"Tell me about ECE facilities."')
    st.info('"What is the mission of Civil Engineering?"')
    
    st.markdown("---")
    st.caption("System Status: **Online** ✅")
    st.caption("Engine: FAISS + FLAN-T5")


# --- MAIN CHAT INTERFACE ---
st.title("Institutional Knowledge Base")

# Initialize backend (loads instantly after first cache)
with st.spinner("Waking up the assistant..."):
    pipeline = load_pipeline()

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat Input Area
if prompt := st.chat_input("Ask about the college..."):
    
    # 1. Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
        
    # 2. Add to session state
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # 3. Generate response with spinner
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            start_time = time.time()
            
            # Call backend pipeline
            try:
                result = pipeline.process_query(prompt)
                answer = result.get("answer", "An error occurred.")
            except Exception as e:
                logger.error(f"UI Error: {e}")
                answer = "I'm sorry, I encountered a technical issue while searching the knowledge base."
                
            elapsed = round(time.time() - start_time, 2)
            logger.info(f"Query processed in {elapsed}s.")
            
        # Display answer
        st.markdown(answer)
        
    # 4. Save assistant response to state
    st.session_state.messages.append({"role": "assistant", "content": answer})
