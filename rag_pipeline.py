import os
from types import MethodType
from typing import List, Dict, Any, Tuple
import pypdf
from dotenv import load_dotenv

# LangChain Imports
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory
from langchain_qdrant import QdrantVectorStore
# Qdrant Imports
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.http.models import Distance, VectorParams

class RAGPipeline:
    def __init__(self):
        # Load environment variables
        load_dotenv()
        
        self.embedding_model_name = "all-MiniLM-L6-v2"
        self.embeddings = None
        self.qdrant_client = None
        self.vector_store = None
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            input_key="question",
            output_key="answer",
            return_messages=True,
        )
        self.collection_name = os.getenv("QDRANT_COLLECTION_NAME", "pdf_rag_collection")
        
        # Initialize components
        self._init_embeddings()
        self._init_qdrant()

    def _init_embeddings(self):
        """Initializes the lightweight Hugging Face embedding model locally."""
        try:
            # HuggingFaceEmbeddings runs locally and caches the model
            self.embeddings = HuggingFaceEmbeddings(
                model_name=self.embedding_model_name,
                model_kwargs={"device": "cpu"},  # Force CPU for lightweight resource usage
                encode_kwargs={"normalize_embeddings": True}
            )
        except Exception as e:
            print(f"Error loading embedding model: {e}")
            # Fallback to a basic mock embedding or re-raise
            raise RuntimeError(f"Could not load HuggingFace Embedding model: {e}")

    def _get_embedding_dimension(self) -> int:
        """Returns the vector size used by the current embedding model."""
        return len(self.embeddings.embed_query("dimension probe"))

    def _ensure_collection(self):
        """Creates the target Qdrant collection when it does not already exist."""
        try:
            self.qdrant_client.get_collection(self.collection_name)
            return
        except UnexpectedResponse:
            self.qdrant_client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self._get_embedding_dimension(),
                    distance=Distance.COSINE,
                ),
            )

    def _install_qdrant_search_compatibility(self):
        """Adds a `search` method for newer qdrant-client versions used by langchain-qdrant."""
        if hasattr(self.qdrant_client, "search"):
            return

        def search(
            client,
            collection_name,
            query_vector=None,
            query_filter=None,
            search_params=None,
            limit=10,
            offset=None,
            with_payload=True,
            with_vectors=False,
            score_threshold=None,
            consistency=None,
            shard_key_selector=None,
            **kwargs,
        ):
            if isinstance(query_vector, tuple) and len(query_vector) == 2:
                using, query = query_vector
            else:
                using, query = None, query_vector

            response = client.query_points(
                collection_name=collection_name,
                query=query,
                using=using,
                query_filter=query_filter,
                search_params=search_params,
                limit=limit,
                offset=offset,
                with_payload=with_payload,
                with_vectors=with_vectors,
                score_threshold=score_threshold,
                consistency=consistency,
                shard_key_selector=shard_key_selector,
                **kwargs,
            )
            return response.points

        self.qdrant_client.search = MethodType(search, self.qdrant_client)

    def _init_qdrant(self):
        """Initializes Qdrant Client. Falls back to in-memory mode if credentials aren't provided."""
        qdrant_url = os.getenv("QDRANT_URL")
        qdrant_api_key = os.getenv("QDRANT_API_KEY")

        if qdrant_url:
            print(f"Connecting to Qdrant server at: {qdrant_url}")
            try:
                self.qdrant_client = QdrantClient(
                    url=qdrant_url,
                    api_key=qdrant_api_key if qdrant_api_key else None,
                    timeout=10
                )
                # Test connection
                self.qdrant_client.get_collections()
                self.db_type = "Cloud/Server Qdrant"
            except Exception as e:
                print(f"Failed to connect to external Qdrant server: {e}. Falling back to in-memory Qdrant.")
                self.qdrant_client = QdrantClient(":memory:")
                self.db_type = "Local In-Memory (Server connection failed)"
        else:
            print("No Qdrant URL provided. Using local in-memory Qdrant database.")
            self.qdrant_client = QdrantClient(":memory:")
            self.db_type = "Local In-Memory"

        self._install_qdrant_search_compatibility()
        self._ensure_collection()

        # Recreate vector store wrapper
        self.sync_vector_store()

    def sync_vector_store(self):
        """Syncs the LangChain Qdrant vector store wrapper with the client."""
        self._ensure_collection()

        self.vector_store = QdrantVectorStore(
            client=self.qdrant_client,
            collection_name=self.collection_name,
            embedding=self.embeddings
        )

    def is_db_empty(self) -> bool:
        """Checks if the Qdrant database collection has any records."""
        try:
            collections = [c.name for c in self.qdrant_client.get_collections().collections]
            if self.collection_name not in collections:
                return True
            
            # Get collection info
            info = self.qdrant_client.get_collection(self.collection_name)
            return info.points_count == 0
        except Exception:
            return True

    def clear_database(self) -> bool:
        """Deletes the current collection in Qdrant and re-initializes it."""
        try:
            collections = [c.name for c in self.qdrant_client.get_collections().collections]
            if self.collection_name in collections:
                self.qdrant_client.delete_collection(self.collection_name)
                print(f"Deleted collection: {self.collection_name}")
            
            # Recreate vector store
            self.sync_vector_store()
            return True
        except Exception as e:
            print(f"Error clearing database: {e}")
            return False

    def clear_conversation_memory(self):
        """Clears the in-memory chat history used for follow-up question understanding."""
        self.memory.clear()

    def process_pdf(self, file_bytes: bytes, filename: str) -> Dict[str, Any]:
        """
        Parses a PDF from bytes, chunks the text, and uploads vectors to Qdrant.
        Does not require saving files to disk.
        """
        import io
        
        try:
            # 1. Parse PDF in memory
            pdf_file = io.BytesIO(file_bytes)
            reader = pypdf.PdfReader(pdf_file)
            
            raw_documents = []
            total_pages = len(reader.pages)
            
            for page_num in range(total_pages):
                page = reader.pages[page_num]
                page_text = page.extract_text()
                
                if page_text and page_text.strip():
                    doc = Document(
                        page_content=page_text,
                        metadata={
                            "source": filename,
                            "page": page_num + 1,
                            "total_pages": total_pages
                        }
                    )
                    raw_documents.append(doc)
            
            if not raw_documents:
                return {"success": False, "message": "No extractable text found in the PDF."}

            # 2. Chunk text semantically
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
                length_function=len
            )
            split_docs = text_splitter.split_documents(raw_documents)
            
            # 3. Add to Qdrant vector store
            # LangChain Qdrant will automatically build the collection and index
            self.vector_store.add_documents(split_docs)
            
            return {
                "success": True,
                "message": f"Successfully ingested PDF: {filename}",
                "pages_processed": total_pages,
                "chunks_created": len(split_docs)
            }
            
        except Exception as e:
            print(f"Error processing PDF {filename}: {e}")
            return {"success": False, "message": f"Failed to process PDF: {str(e)}"}
    def process_pdf_with_progress(self, file_bytes: bytes, filename: str, progress_callback=None) -> Dict[str, Any]:
        """
        Parses a PDF from bytes, chunks the text, and uploads vectors to Qdrant with progress tracking.
        Processes in batches to prevent timeouts on large PDFs.
        """
        import io
        
        try:
            # 1. Parse PDF in memory
            pdf_file = io.BytesIO(file_bytes)
            reader = pypdf.PdfReader(pdf_file)
            
            raw_documents = []
            total_pages = len(reader.pages)
            
            for page_num in range(total_pages):
                page = reader.pages[page_num]
                page_text = page.extract_text()
                
                if page_text and page_text.strip():
                    doc = Document(
                        page_content=page_text,
                        metadata={
                            "source": filename,
                            "page": page_num + 1,
                            "total_pages": total_pages
                        }
                    )
                    raw_documents.append(doc)
                
                if progress_callback:
                    progress_callback(f"Parsed {page_num + 1}/{total_pages} pages")
            
            if not raw_documents:
                return {"success": False, "message": "No extractable text found in the PDF."}

            # 2. Chunk text semantically
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
                length_function=len
            )
            split_docs = text_splitter.split_documents(raw_documents)
            
            if progress_callback:
                progress_callback(f"Created {len(split_docs)} chunks from {total_pages} pages")
            
            # 3. Add to Qdrant vector store in batches to prevent timeout
            batch_size = 10  # Process 10 chunks at a time
            total_chunks = len(split_docs)
            
            for i in range(0, total_chunks, batch_size):
                batch = split_docs[i:i + batch_size]
                self.vector_store.add_documents(batch)
                
                if progress_callback:
                    progress_callback(f"Processed {min(i + batch_size, total_chunks)}/{total_chunks} chunks")
            
            return {
                "success": True,
                "message": f"Successfully ingested PDF: {filename}",
                "pages_processed": total_pages,
                "chunks_created": len(split_docs)
            }
            
        except Exception as e:
            print(f"Error processing PDF {filename}: {e}")
            import traceback
            traceback.print_exc()
            return {"success": False, "message": f"Failed to process PDF: {str(e)}"}

    def ask_question(self, question: str) -> Dict[str, Any]:
        """
        Retrieves matching chunks and calls Gemini LLM to answer the user query.
        Returns the answer and the source passages with metadata.
        """
        gemini_api_key = os.getenv("GEMINI_API_KEY")
        if not gemini_api_key:
            return {
                "answer": "⚠️ **Missing Gemini API Key!** Please configure the `GEMINI_API_KEY` in your `.env` file to enable question answering.",
                "sources": []
            }
        
        try:
            # Initialize Gemini Chat model
            # gemini-1.5-flash is fast, cheap, and very accurate for RAG
            llm = ChatGoogleGenerativeAI(
                model="gemini-2.5-flash",
                google_api_key=gemini_api_key,
                temperature=0.2,
                max_tokens=1024
            )
            
            # Define prompt template to ensure premium responses with proper citations
            prompt_template = """You are an expert AI academic research assistant. 
Use the following pieces of retrieved context to answer the question at the end. 
If the answer cannot be found in the context, politely state that you do not have enough information in the uploaded document to answer it. DO NOT try to make up an answer.
Provide a clear, detailed, and professional response. Maintain academic rigor.

Retrieved Context:
{context}

Question: {question}

Helpful and professional Answer:"""
            
            QA_PROMPT = PromptTemplate(
                template=prompt_template, 
                input_variables=["context", "question"]
            )
            
            # Retrieve similar chunks (k=4 is standard and fits well in context)
            retriever = self.vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 4}
            )

            # Build a conversational retrieval chain backed by buffer memory
            qa_chain = ConversationalRetrievalChain.from_llm(
                llm=llm,
                retriever=retriever,
                memory=self.memory,
                return_source_documents=True,
                combine_docs_chain_kwargs={"prompt": QA_PROMPT},
            )
            
            # Run query with conversational memory
            result = qa_chain.invoke({"question": question})
            
            # Format answer and source passages
            answer = result.get("answer") or result.get("result") or "No answer could be generated."
            source_documents = result.get("source_documents", [])
            
            formatted_sources = []
            for doc in source_documents:
                formatted_sources.append({
                    "content": doc.page_content,
                    "page": doc.metadata.get("page", "Unknown"),
                    "source": doc.metadata.get("source", "Unknown"),
                    "total_pages": doc.metadata.get("total_pages", "Unknown")
                })
                
            return {
                "success": True,
                "answer": answer,
                "sources": formatted_sources
            }
            
        except Exception as e:
            print(f"Error querying Gemini/Qdrant: {e}")
            return {
                "success": False,
                "answer": f"❌ **An error occurred while answering your question:** {str(e)}\n\nPlease double check that your `GEMINI_API_KEY` is correct and has the necessary permissions.",
                "sources": []
            }
