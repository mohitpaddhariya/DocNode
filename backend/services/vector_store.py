import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from core.config import settings

class VectorStoreService:
    def __init__(self):
        # Using a highly efficient local embedding model
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
        # Initialize Chroma vector store pointing to our local directory
        self.vectorstore = Chroma(
            persist_directory=settings.CHROMA_PERSIST_DIR,
            embedding_function=self.embeddings
        )

    def ingest_pdf(self, file_path: str) -> int:
        """Loads a PDF, chunks it, and adds it to the vector store."""
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        
        # Split documents into smaller semantic chunks
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents(docs)
        
        if not splits:
            raise ValueError("No extractable text found in this PDF. It might be an image-only scan.")
            
        # Add to ChromaDB
        self.vectorstore.add_documents(splits)
        return len(splits)

    def retrieve(self, query: str, k: int = 4):
        """Retrieves top k chunks matching the query."""
        return self.vectorstore.similarity_search(query, k=k)

    def list_documents(self):
        """Returns a list of unique document sources."""
        data = self.vectorstore.get(include=['metadatas'])
        sources = set()
        if data and 'metadatas' in data and data['metadatas']:
            for meta in data['metadatas']:
                if meta and 'source' in meta:
                    sources.add(os.path.basename(meta['source']))
        return list(sources)

    def delete_document(self, filename: str):
        """Deletes all chunks associated with a specific filename."""
        data = self.vectorstore.get(include=['metadatas'])
        ids_to_delete = []
        if data and 'metadatas' in data and data['metadatas']:
            for i, meta in enumerate(data['metadatas']):
                if meta and 'source' in meta and os.path.basename(meta['source']) == filename:
                    ids_to_delete.append(data['ids'][i])
        
        if ids_to_delete:
            self.vectorstore.delete(ids=ids_to_delete)
            return len(ids_to_delete)
        return 0

# Singleton instance to be imported across the app
vector_store_service = VectorStoreService()
