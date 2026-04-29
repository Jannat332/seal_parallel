"""
RAG (Retrieval-Augmented Generation) module for the Medical Chatbot System.

This module implements retrieval-augmented generation using:
- FAISS for vector similarity search
- SentenceTransformers for text embeddings
- Fallback keyword-based retrieval when dependencies unavailable

The RAG system builds a document corpus from the knowledge graph
and provides semantic search capabilities.

Author: Medical Chatbot System
Version: 1.0.0
"""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import config

# Try to import optional dependencies
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False


class RAGSystem:
    """
    Retrieval-Augmented Generation system using FAISS and sentence-transformers.
    
    This class provides semantic document retrieval capabilities by:
    - Building a document corpus from the knowledge graph
    - Creating vector embeddings using sentence-transformers
    - Indexing documents using FAISS for fast similarity search
    - Providing fallback keyword-based retrieval when dependencies unavailable
    
    Attributes:
        model: SentenceTransformer model for embeddings
        index: FAISS index for vector search
        documents: List of document dictionaries
        initialized: Whether RAG system initialized successfully
        
    Example:
        >>> rag = RAGSystem()
        >>> docs, score = rag.retrieve("I have fever and cough")
        >>> print(docs[0]["disease"])  # Output: flu
    """
    
    def __init__(self):
        """Initialize the RAG system."""
        self.model: Optional[Any] = None
        self.index: Optional[Any] = None
        self.documents: List[Dict[str, Any]] = []
        self.initialized = False
        self._initialize()
    
    def _initialize(self) -> None:
        """
        Initialize the RAG system.
        
        Attempts to initialize with sentence-transformers and FAISS.
        Falls back to keyword-based retrieval if dependencies unavailable.
        """
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            print("[RAG] Warning: sentence-transformers not available. Using fallback.")
            self._initialize_fallback()
            return
        
        if not FAISS_AVAILABLE:
            print("[RAG] Warning: faiss-cpu not available. Using fallback.")
            self._initialize_fallback()
            return
        
        try:
            # Load sentence transformer model
            self.model = SentenceTransformer(config.EMBEDDING_MODEL)
            
            # Build document corpus from KG
            self._build_document_corpus()
            
            # Create FAISS index
            self._create_index()
            
            self.initialized = True
            print("[RAG] Initialized successfully with sentence-transformers and FAISS.")
        except Exception as e:
            print(f"[RAG] Error initializing: {e}. Using fallback.")
            self._initialize_fallback()
    
    def _initialize_fallback(self) -> None:
        """
        Initialize with simple keyword-based fallback.
        
        Used when sentence-transformers or FAISS are not available.
        Builds document corpus without vector embeddings.
        """
        self._build_document_corpus()
        self.initialized = True
        print("[RAG] Initialized with keyword-based fallback.")
    
    def _build_document_corpus(self) -> None:
        """
        Build document corpus from knowledge graph.
        
        Creates documents from KG triples and adds additional
        medical context documents for richer retrieval.
        """
        self.documents = []
        
        for disease, relation, symptom in config.KG_TRIPLES:
            doc = {
                "text": f"{disease} has symptom {symptom.replace('_', ' ')}",
                "disease": disease,
                "symptom": symptom,
                "embedding": None
            }
            self.documents.append(doc)
        
        # Add additional medical context documents
        context_docs = [
            {"text": "Flu is a viral infection that affects the respiratory system.", "disease": "flu", "symptom": "general"},
            {"text": "Common cold is a viral infection of the upper respiratory tract.", "disease": "cold", "symptom": "general"},
            {"text": "Migraine is a neurological condition causing severe headaches.", "disease": "migraine", "symptom": "general"},
            {"text": "Asthma is a chronic condition affecting the airways.", "disease": "asthma", "symptom": "general"},
            {"text": "Diabetes is a metabolic disorder affecting blood sugar regulation.", "disease": "diabetes", "symptom": "general"},
            {"text": "Hypertension is high blood pressure condition.", "disease": "hypertension", "symptom": "general"},
            {"text": "Allergy is an immune response to foreign substances.", "disease": "allergy", "symptom": "general"},
            {"text": "Gastritis is inflammation of the stomach lining.", "disease": "gastritis", "symptom": "general"},
            {"text": "Anemia is a condition with low red blood cell count.", "disease": "anemia", "symptom": "general"},
            {"text": "Arthritis causes inflammation of the joints.", "disease": "arthritis", "symptom": "general"},
            {"text": "Depression is a mental health disorder affecting mood.", "disease": "depression", "symptom": "general"},
            {"text": "Anxiety is a mental health disorder causing worry and fear.", "disease": "anxiety", "symptom": "general"},
        ]
        
        for doc in context_docs:
            self.documents.append({
                "text": doc["text"],
                "disease": doc["disease"],
                "symptom": doc["symptom"],
                "embedding": None
            })
    
    def _create_index(self) -> None:
        """
        Create FAISS index for vector search.
        
        Generates embeddings for all documents and creates
        a FAISS index for fast similarity search.
        """
        if not self.initialized or self.model is None:
            return
        
        try:
            # Generate embeddings for documents
            texts = [doc["text"] for doc in self.documents]
            embeddings = self.model.encode(texts, show_progress_bar=False)
            
            # Create FAISS index
            dimension = embeddings.shape[1]
            self.index = faiss.IndexFlatL2(dimension)
            self.index.add(embeddings.astype('float32'))
            
            # Store embeddings in documents
            for i, doc in enumerate(self.documents):
                doc["embedding"] = embeddings[i]
            
            print(f"[RAG] FAISS index created with {len(self.documents)} documents.")
        except Exception as e:
            print(f"[RAG] Error creating FAISS index: {e}")
            self.index = None
    
    def retrieve(self, query: str, top_k: int = 5) -> Tuple[List[Dict[str, Any]], float]:
        """
        Retrieve relevant documents for a query.
        
        Searches the document corpus for documents relevant to
        the input query and returns the top_k most similar documents.
        
        Args:
            query: The query text to search for
            top_k: Number of documents to retrieve (default: 5)
            
        Returns:
            Tuple of (retrieved_documents, retrieval_score):
                - retrieved_documents: List of document dicts with similarity scores
                - retrieval_score: Average similarity score of top results
                
        Example:
            >>> rag = RAGSystem()
            >>> docs, score = rag.retrieve("I have fever and cough")
            >>> print(docs[0]["disease"])  # Output: flu
        """
        if not self.documents:
            return [], 0.0
        
        if self.index is not None and self.model is not None:
            return self._retrieve_faiss(query, top_k)
        else:
            return self._retrieve_fallback(query, top_k)
    
    def _retrieve_faiss(self, query: str, top_k: int) -> Tuple[List[Dict[str, Any]], float]:
        """
        Retrieve documents using FAISS vector index.
        
        Uses semantic embeddings to find similar documents.
        
        Args:
            query: The query text
            top_k: Number of documents to retrieve
            
        Returns:
            Tuple of (documents, score)
        """
        try:
            # Encode query
            query_embedding = self.model.encode([query], show_progress_bar=False)
            
            # Search index
            distances, indices = self.index.search(query_embedding.astype('float32'), top_k)
            
            # Build results
            retrieved_docs = []
            for idx, distance in zip(indices[0], distances[0]):
                if idx < len(self.documents):
                    doc = self.documents[idx].copy()
                    # Convert distance to similarity score (lower distance = higher similarity)
                    similarity = 1.0 / (1.0 + distance)
                    doc["similarity"] = similarity
                    retrieved_docs.append(doc)
            
            # Calculate retrieval score
            retrieval_score = sum(doc["similarity"] for doc in retrieved_docs) / len(retrieved_docs) if retrieved_docs else 0.0
            
            return retrieved_docs, retrieval_score
        except Exception as e:
            print(f"[RAG] FAISS retrieval error: {e}")
            return self._retrieve_fallback(query, top_k)
    
    def _retrieve_fallback(self, query: str, top_k: int) -> Tuple[List[Dict[str, Any]], float]:
        """
        Fallback retrieval using keyword matching.
        
        Used when FAISS is not available. Uses Jaccard similarity
        between query words and document words.
        
        Args:
            query: The query text
            top_k: Number of documents to retrieve
            
        Returns:
            Tuple of (documents, score)
        """
        query_lower = query.lower()
        query_words = set(query_lower.split())
        
        scored_docs = []
        for doc in self.documents:
            doc_text = doc["text"].lower()
            doc_words = set(doc_text.split())
            
            # Calculate Jaccard similarity
            intersection = len(query_words & doc_words)
            union = len(query_words | doc_words)
            similarity = intersection / union if union > 0 else 0.0
            
            if similarity > 0:
                scored_docs.append((doc, similarity))
        
        # Sort by similarity
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        # Get top k
        top_docs = scored_docs[:top_k]
        
        retrieved_docs = []
        for doc, similarity in top_docs:
            d = doc.copy()
            d["similarity"] = similarity
            retrieved_docs.append(d)
        
        retrieval_score = sum(doc["similarity"] for doc in retrieved_docs) / len(retrieved_docs) if retrieved_docs else 0.0
        
        return retrieved_docs, retrieval_score
    
    def verify_claim(self, claim: str) -> Tuple[bool, str]:
        """
        Verify a claim against retrieved documents.
        
        Checks if a claim is supported by any retrieved documents
        by comparing keyword overlap.
        
        Args:
            claim: The claim text to verify
            
        Returns:
            Tuple of (is_supported, source):
                - is_supported: True if claim is supported by RAG
                - source: "RAG" if supported, "None" otherwise
                
        Example:
            >>> rag = RAGSystem()
            >>> supported, source = rag.verify_claim("flu causes fever")
            >>> print(supported, source)  # Output: True RAG
        """
        retrieved_docs, _ = self.retrieve(claim, top_k=3)
        
        claim_lower = claim.lower()
        for doc in retrieved_docs:
            doc_text = doc["text"].lower()
            # Check if claim keywords appear in document
            claim_words = set(claim_lower.split())
            doc_words = set(doc_text.split())
            overlap = len(claim_words & doc_words)
            
            if overlap >= 2:
                return True, "RAG"
        
        return False, "None"


# Global RAG instance (singleton pattern)
_rag_instance = None


def get_rag() -> RAGSystem:
    """
    Get the global RAG system instance.
    
    Implements singleton pattern to ensure only one
    RAGSystem instance exists.
    
    Returns:
        The global RAGSystem instance
        
    Example:
        >>> rag = get_rag()
        >>> docs, score = rag.retrieve("I have fever")
    """
    global _rag_instance
    if _rag_instance is None:
        _rag_instance = RAGSystem()
    return _rag_instance


def retrieve_docs(query: str, top_k: int = 5) -> Tuple[List[Dict[str, Any]], float]:
    """
    Retrieve documents for a query (convenience function).
    
    Args:
        query: The query text to search for
        top_k: Number of documents to retrieve
        
    Returns:
        Tuple of (retrieved_documents, retrieval_score)
        
    Example:
        >>> docs, score = retrieve_docs("I have fever and cough")
    """
    rag = get_rag()
    return rag.retrieve(query, top_k)