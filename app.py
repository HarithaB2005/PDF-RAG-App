import streamlit as st
import os
import logging
import re
import warnings
from dotenv import load_dotenv

from rag_pipeline import RAGPipeline


class _TransformersPathAliasFilter(logging.Filter):
    _pattern = re.compile(r"Accessing `__path__` from `\.models\.[^`]+`. Returning `__path__` instead\.")

    def filter(self, record):
        return not self._pattern.search(record.getMessage())


logging.getLogger("transformers").addFilter(_TransformersPathAliasFilter())
warnings.filterwarnings("ignore", category=DeprecationWarning, module="transformers")
# Set page configuration - Page Title, Icon, Layout
st.set_page_config(
    page_title="PDF Intelligence Engine - RAG app",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium CSS injection for glassmorphism styling
def inject_custom_css():
    st.markdown("""
    <style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    /* Global styling */
    * {
        font-family: 'Outfit', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Styling the Main Area Header */
    .main-title {
        background: linear-gradient(135deg, #00f2fe 0%, #4facfe 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 2.8rem;
        margin-bottom: 5px;
        letter-spacing: -1px;
    }
    
    .subtitle {
        color: #9ca3af;
        font-size: 1.1rem;
        margin-bottom: 25px;
        font-weight: 300;
    }
    
    /* Premium glassmorphism cards */
    .glass-card {
        background: rgba(17, 24, 39, 0.7);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 20px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    
    .glass-card:hover {
        border-color: rgba(0, 242, 254, 0.3);
        transform: translateY(-2px);
    }
    
    /* Sidebar styling enhancements */
    section[data-testid="stSidebar"] {
        background: rgba(17, 24, 39, 0.95);
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    
    section[data-testid="stSidebar"] .sidebar-content {
        background: transparent;
    }
    
    /* Welcome cards grid */
    .feature-grid {
        display: grid;
        grid-template-columns: 1fr 1fr 1fr;
        gap: 20px;
        margin-top: 15px;
    }
    
    .feature-card {
        background: rgba(17, 24, 39, 0.5);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 18px;
        text-align: left;
        transition: all 0.3s ease;
    }
    
    .feature-card:hover {
        background: rgba(17, 24, 39, 0.8);
        border-color: rgba(0, 242, 254, 0.2);
    }
    
    .feature-icon {
        font-size: 1.8rem;
        margin-bottom: 10px;
    }
    
    .feature-title {
        font-weight: 600;
        font-size: 1.1rem;
        color: #ffffff;
        margin-bottom: 6px;
    }
    
    .feature-desc {
        font-size: 0.9rem;
        color: #9ca3af;
        line-height: 1.4;
    }
    
    /* Source item styling */
    .source-block {
        border-left: 3px solid #00f2fe;
        background: rgba(255, 255, 255, 0.02);
        padding: 12px;
        margin-top: 10px;
        border-radius: 0 8px 8px 0;
        font-size: 0.9rem;
    }
    
    .source-meta {
        font-weight: 600;
        color: #00f2fe;
        margin-bottom: 5px;
        font-size: 0.85rem;
    }
    
    /* Custom chat message elements */
    .user-msg {
        background: rgba(59, 130, 246, 0.15);
        border: 1px solid rgba(59, 130, 246, 0.25);
        border-radius: 14px 14px 0 14px;
        padding: 15px;
        margin-bottom: 12px;
    }
    
    .ai-msg {
        background: rgba(17, 24, 39, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px 14px 14px 0;
        padding: 15px;
        margin-bottom: 12px;
    }
    
    </style>
    """, unsafe_allow_html=True)

# Main Application Entry
def main():
    inject_custom_css()
    
    # Load env variables to check setup
    load_dotenv()
    
    # Initialize RAG Pipeline in session state to cache the model initialization
    if "pipeline" not in st.session_state:
        with st.spinner("🧠 Initializing AI Embeddings & Vector Database..."):
            try:
                st.session_state.pipeline = RAGPipeline()
            except Exception as e:
                st.error(f"Failed to initialize pipeline: {e}")
                st.stop()
                
    pipeline = st.session_state.pipeline
    
    # Initialize chat history and doc metadata in session state
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
        
    if "current_file" not in st.session_state:
        st.session_state.current_file = None
        
    if "doc_stats" not in st.session_state:
        st.session_state.doc_stats = None

    # ==========================================
    # SIDEBAR SETUP (File Upload & DB Info)
    # ==========================================
    with st.sidebar:
        # Title branding with linear gradient emoji support
        st.markdown("<h2 style='margin-bottom:0; font-weight:700;'>🧠 PDF Intelligence</h2>", unsafe_allow_html=True)
        st.markdown("<div style='color:#9ca3af; font-size:0.9rem; margin-bottom:20px;'>Advanced LangChain & Qdrant RAG</div>", unsafe_allow_html=True)
        
        st.markdown("---")
        
        # 1. FILE UPLOAD SECTION
        st.markdown("### 📂 Upload Document")
        uploaded_file = st.file_uploader(
            "Upload research papers, reports, or textbooks",
            type=["pdf"],
            help="Supported format: PDF up to 50MB"
        )
        
        # Handle file ingestion
        if uploaded_file is not None:
            # Check if this file is already uploaded
            if st.session_state.current_file != uploaded_file.name:
                progress_placeholder = st.empty()
                progress_bar = st.progress(0)
                
                def update_progress(message):
                    progress_placeholder.info(f"⏳ {message}")
                
                try:
                    file_bytes = uploaded_file.read()
                    result = pipeline.process_pdf_with_progress(file_bytes, uploaded_file.name, update_progress)
                    
                    if result.get("success"):
                        st.session_state.current_file = uploaded_file.name
                        st.session_state.doc_stats = {
                            "pages": result["pages_processed"],
                            "chunks": result["chunks_created"]
                        }
                        progress_bar.progress(100)
                        progress_placeholder.empty()
                        progress_bar.empty()
                        st.success(f"Successfully loaded {uploaded_file.name}!")
                    else:
                        progress_placeholder.empty()
                        progress_bar.empty()
                        st.error(result.get("message", "Processing failed."))
                except Exception as e:
                    progress_placeholder.empty()
                    progress_bar.empty()
                    st.error(f"Unexpected error while processing the PDF: {e}")
        
        # 2. CURRENT DOCUMENT STATS
        if st.session_state.current_file:
            st.markdown("### 📊 Document Metadata")
            stats = st.session_state.doc_stats
            st.markdown(f"""
            <div class='glass-card' style='padding:12px; margin-bottom:15px;'>
                <div style='font-size:0.85rem; color:#9ca3af; margin-bottom:4px;'>ACTIVE DOCUMENT</div>
                <div style='font-weight:600; color:#00f2fe; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;'>{st.session_state.current_file}</div>
                <div style='display:flex; justify-content:space-between; margin-top:8px; font-size:0.9rem;'>
                    <span>📄 Total Pages: <b>{stats["pages"]}</b></span>
                    <span>🧩 Chunks: <b>{stats["chunks"]}</b></span>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Button to clear index
            if st.button("🗑️ Clear Indexed Document", use_container_width=True):
                with st.spinner("Clearing Database..."):
                    if pipeline.clear_database():
                        st.session_state.current_file = None
                        st.session_state.doc_stats = None
                        st.session_state.chat_history = []
                        pipeline.clear_conversation_memory()
                        st.success("Database and chat cleared successfully!")
                        st.rerun()
                    else:
                        st.error("Failed to clear database.")

        st.markdown("---")
        
        # 3. SECURE CREDENTIALS AND DB TYPE INDICATOR
        st.markdown("### 🔒 Infrastructure Status")
        
        # Connection status light
        is_cloud = "Cloud" in pipeline.db_type
        status_color = "#00f2fe" if is_cloud else "#10B981"
        st.markdown(f"""
        <div style='display:flex; align-items:center; gap:8px; margin-bottom:10px;'>
            <div style='width:10px; height:10px; border-radius:50%; background-color:{status_color}; box-shadow:0 0 8px {status_color};'></div>
            <span style='font-size:0.9rem; font-weight:600;'>{pipeline.db_type} Vector Store</span>
        </div>
        """, unsafe_allow_html=True)
        
        # Confirming secure environment variable setup
        st.info("💡 **Secure Setup**: Qdrant endpoints and Gemini API keys are loaded securely from environment variables (`.env`) to keep your credentials safe from frontend leakage.")

    # ==========================================
    # MAIN AREA SETUP
    # ==========================================
    
    # Check if Gemini API key is configured
    has_api_key = os.getenv("GEMINI_API_KEY") is not None
    if not has_api_key:
        st.warning("⚠️ **Gemini API Key is not set in your environment!**\nPlease duplicate `.env.example` to `.env` and enter your `GEMINI_API_KEY` from Google AI Studio to unlock full RAG processing capabilities.")

    # Main area titles
    st.markdown("<h1 class='main-title'>⚡ AI Academic Search & RAG Engine</h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Explore your documents, verify source claims, and receive AI responses cited by pages.</p>", unsafe_allow_html=True)
    
    # If no file is loaded, show a gorgeous welcome screen with getting-started instruction cards
    if not st.session_state.current_file:
        st.markdown("""
        <div class='glass-card' style='padding:30px; text-align:center;'>
            <div style='font-size:3.5rem; margin-bottom:10px;'>👋 Welcome to your PDF RAG Assistant</div>
            <h3 style='font-weight:600; margin-bottom:15px; color:#ffffff;'>Unlock semantic understanding inside your documents</h3>
            <p style='color:#9ca3af; max-width:600px; margin: 0 auto 25px auto;'>
                This professional cognitive agent parses your PDF, builds micro-embeddings with <b>all-MiniLM-L6-v2</b>, 
                indexes them into the high-performance <b>Qdrant database</b>, and uses <b>Google Gemini</b> 
                to address complex academic queries with zero credentials leakage.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Grid layout for steps
        st.markdown("""
        <div class='feature-grid'>
            <div class='feature-card'>
                <div class='feature-icon'>📂</div>
                <div class='feature-title'>1. Ingest PDF</div>
                <div class='feature-desc'>Upload any PDF in the sidebar. The text is parsed directly in memory (no disk caching, fast and secure).</div>
            </div>
            <div class='feature-card'>
                <div class='feature-icon'>🧠</div>
                <div class='feature-title'>2. Chunk & Embed</div>
                <div class='feature-desc'>Recursive text splitters divide text into 1000-character overlaps, creating dense vector semantic keys.</div>
            </div>
            <div class='feature-card'>
                <div class='feature-icon'>💬</div>
                <div class='feature-title'>3. Verify Citations</div>
                <div class='feature-desc'>Chat naturally. Every claim is validated against retrieved blocks, displaying the exact page numbers as source claims.</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    else:
        # Document loaded successfully. Let's render the Active doc banner
        st.markdown(f"""
        <div class='glass-card' style='padding: 12px 20px; display: flex; align-items: center; justify-content: space-between; border-left: 4px solid #00f2fe; margin-bottom: 25px;'>
            <div>
                <span style='font-size:0.85rem; color:#9ca3af; display:block;'>ACTIVE PDF WORKING SESSION</span>
                <span style='font-weight:600; color:#f3f4f6; font-size:1.1rem;'>📖 {st.session_state.current_file}</span>
            </div>
            <div style='background:rgba(0, 242, 254, 0.1); border:1px solid rgba(0, 242, 254, 0.2); border-radius:30px; padding:4px 15px; font-size:0.85rem; font-weight:600; color:#00f2fe;'>
                {st.session_state.doc_stats["pages"]} Pages Indexed
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Render Chat History
        for message in st.session_state.chat_history:
            role = message["role"]
            content = message["content"]
            sources = message.get("sources", [])
            
            if role == "user":
                # Styled user container
                st.markdown(f"""
                <div class='user-msg'>
                    <div style='font-weight:700; color:#60a5fa; font-size:0.85rem; margin-bottom:4px;'>👨‍💻 YOU</div>
                    <div style='color:#e5e7eb; font-size:1rem; line-height:1.5;'>{content}</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                # Styled Assistant Container
                st.markdown(f"""
                <div class='ai-msg'>
                    <div style='font-weight:700; color:#00f2fe; font-size:0.85rem; margin-bottom:4px;'>🤖 COGNITIVE RAG AGENT</div>
                    <div style='color:#f3f4f6; font-size:1rem; line-height:1.5;'>{content}</div>
                </div>
                """, unsafe_allow_html=True)
                
                # Render Sources if available
                if sources:
                    with st.expander("🔍 Show Retrieved Sources (Page Citations)", expanded=False):
                        for index, source in enumerate(sources):
                            st.markdown(f"""
                            <div class='source-block'>
                                <div class='source-meta'>📌 Source Document: {source['source']} | Page {source['page']} of {source['total_pages']}</div>
                                <div style='color:#d1d5db; line-height:1.4; font-style:italic;'>"...{source['content'].strip()}..."</div>
                            </div>
                            """, unsafe_allow_html=True)

        # Clear Chat button under conversation
        if st.session_state.chat_history:
            if st.button("🗑️ Clear Chat History"):
                st.session_state.chat_history = []
                pipeline.clear_conversation_memory()
                st.rerun()

        # Chat Input Form
        st.markdown("---")
        with st.form("chat_form", clear_on_submit=True):
            user_query = st.text_input(
                "💬 Ask a question about the active PDF:",
                placeholder="e.g., What are the main findings in Section 4?",
                key="query_input"
            )
            submit_button = st.form_submit_button("Send Query", use_container_width=True)
            
        if submit_button and user_query:
            if not user_query.strip():
                st.warning("Please enter a valid question.")
            else:
                # Add user query to chat history
                st.session_state.chat_history.append({"role": "user", "content": user_query})
                
                # Perform RAG retrieval and answer generation
                with st.spinner("🤖 Retrieving knowledge & generating answer..."):
                    result = pipeline.ask_question(user_query)
                    
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": result.get("answer", "No answer could be generated."),
                        "sources": result.get("sources", [])
                    })
                    
                st.rerun()

if __name__ == "__main__":
    main()
