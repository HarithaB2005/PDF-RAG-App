# 🧠 PDF Intelligence Engine (LangChain + Qdrant + Gemini RAG)

A professional, state-of-the-art PDF-RAG (Retrieval-Augmented Generation) application designed with a high-fidelity dark-glassmorphism user interface. 

This application parses uploaded PDFs directly in-memory, splits them semantically, embeds them using a lightweight local embedding model (`all-MiniLM-L6-v2`), indexes the vectors in Qdrant (supporting secure in-memory backup or external servers), and leverages Google Gemini to answer questions with full transparency and clickable source-page citations.

---

## ⚡ Key Features

1. **Lightweight Embedding Model**: Uses Hugging Face's `all-MiniLM-L6-v2` (`sentence-transformers`), which runs locally on CPU, consumes minimal RAM, and is completely free.
2. **Zero-Configuration Backup**: If no Qdrant URL is provided in `.env`, the app automatically spins up a local **in-memory Qdrant client**. No server installation is needed for immediate testing.
3. **Double-Blind Security**: API keys and database credentials are read directly from the `.env` file, keeping them completely safe from frontend exposure or code leaks.
4. **Visual Page-by-Page Citations**: Explores and displays retrieved document segments in a collapsible drawer, showing exact matching context text and page numbers.
5. **Memory-Only Ingestion**: PDFs are parsed in-memory using `pypdf`, making processing extremely secure and fast, leaving zero footprint on your disk.

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have **Python 3.10+** installed on your system.

### 2. Configure Environment Variables
1. Duplicate the `.env.example` file and rename it to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Open `.env` and fill in your **Google Gemini API Key** (obtainable for free from [Google AI Studio](https://aistudio.google.com/)):
   ```ini
   GEMINI_API_KEY=AIzaSy...
   ```
3. *(Optional)* If you have an external Qdrant instance (e.g., Qdrant Cloud or Docker), fill in the connection details. Otherwise, leave them empty to use the automatic local in-memory DB:
   ```ini
   QDRANT_URL=
   QDRANT_API_KEY=
   ```

### 3. Create Virtual Environment & Install Dependencies
*(Already set up for you if running on the sandbox)*
```bash
# Create venv
python -m venv .venv

# Activate venv (Windows)
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 4. Run the Streamlit Application
Start the Streamlit development server:
```bash
streamlit run app.py
```
A browser tab will automatically open at `http://localhost:8501`.

---

## 🏗️ Architecture & Component Design

```mermaid
flowchart TD
    A[User PDF Upload] -->|In-Memory Bytes| B[pypdf Parser]
    B -->|Raw Text Pages| C[Recursive Character Splitter]
    C -->|Semantic Chunks| D[Local all-MiniLM-L6-v2 Embeddings]
    D -->|Vectors + Metadata| E[(Qdrant Vector Database)]
    F[User Question] -->|Semantic Search| E
    E -->|Top K Retrieved Chunks| G[Prompt Engineering Context]
    G -->|Augmented Prompt| H[Gemini LLM]
    H -->|Professional Cited Answer| I[Chat Interface UI]
```

### 📦 Major Dependencies Used:
* **Streamlit**: Elegant web interface engine with responsive markdown/HTML rendering.
* **LangChain**: Core RAG orchestration, document splitting, Prompt templates, and QA retrieval chains.
* **Sentence-Transformers**: Local CPU embedding model (`all-MiniLM-L6-v2`) which maps text to 384-dimensional dense vectors.
* **Qdrant Client**: Fast, vector search database engine optimized for scale.
* **PyPDF**: Extracts text structures from PDF streams securely in-memory.
