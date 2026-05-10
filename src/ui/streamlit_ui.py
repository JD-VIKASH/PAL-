import streamlit as st
from src.rag.pipeline import RAGPipeline
from src.utils.constants import APP_TITLE, APP_SUBHEADER, WELCOME_MESSAGE

def run_ui():
    st.set_page_config(page_title=APP_TITLE, page_icon="🎓")
    
    st.title(APP_TITLE)
    st.subheader(APP_SUBHEADER)

    # Initialize RAG Pipeline
    if "rag_pipeline" not in st.session_state:
        with st.spinner("Initializing AI Assistant..."):
            st.session_state.rag_pipeline = RAGPipeline()

    # Chat interface
    if "messages" not in st.session_state:
        st.session_state.messages = [{"role": "assistant", "content": WELCOME_MESSAGE}]

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask about departments, announcements, or resources..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = st.session_state.rag_pipeline.process_query(prompt)
                response = result["response"]
                st.markdown(response)
                
                # Show sources in expander if any
                if result.get("context"):
                    with st.expander("View Sources"):
                        for i, doc in enumerate(result["context"]):
                            st.write(f"Source {i+1}: {doc['content'][:200]}...")
                
        st.session_state.messages.append({"role": "assistant", "content": response})

if __name__ == "__main__":
    run_ui()
