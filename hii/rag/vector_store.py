import os
import faiss
import numpy as np
import pickle
from typing import List, Dict, Any

class LocalFAISSStore:
    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        # IndexFlatIP calculates inner product. If vectors are L2-normalized, IP is equivalent to Cosine Similarity.
        self.index = faiss.IndexFlatIP(dimension)
        self.documents = []  # Stores list of Dict with {"text": str, "metadata": dict}

    def add_documents(self, chunks: List[Dict[str, Any]], embeddings: List[List[float]]):
        """
        L2 normalizes embedding arrays and registers them inside the FAISS index.
        """
        if not chunks or not embeddings:
            return
            
        assert len(chunks) == len(embeddings), "Mismatch between document count and embedding count."
        
        # Convert to float32 numpy array
        vectors = np.array(embeddings, dtype=np.float32)
        
        # Apply L2 normalization
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1e-10, norms)  # Prevent division by zero
        normalized_vectors = vectors / norms
        
        # Add to index
        self.index.add(normalized_vectors)
        self.documents.extend(chunks)

    def similarity_search(self, query_embedding: List[float], k: int = 4, section_filter: str = None) -> List[Dict[str, Any]]:
        """
        Performs inner product search on normalized query vectors, returning the top matches.
        """
        if self.index.ntotal == 0 or not query_embedding:
            return []
            
        # Format query vector
        query_vector = np.array([query_embedding], dtype=np.float32)
        norm = np.linalg.norm(query_vector)
        if norm > 0:
            query_vector = query_vector / norm
            
        # Dynamic calculation of target K
        search_k = min(k, self.index.ntotal)
        
        scores, indices = self.index.search(query_vector, search_k)
        
        results = []
        for idx_in_search, original_idx in enumerate(indices[0]):
            if original_idx == -1 or original_idx >= len(self.documents):
                continue
                
            doc = self.documents[original_idx].copy()
            doc["score"] = float(scores[0][idx_in_search])
            
            # Apply metadata filters if specified
            if section_filter:
                if doc.get("metadata", {}).get("section") == section_filter:
                    results.append(doc)
            else:
                results.append(doc)
                
        return results

    def save(self, filepath: str):
        """
        Saves the FAISS index and documents list locally.
        """
        directory = os.path.dirname(filepath)
        if directory:
            os.makedirs(directory, exist_ok=True)
            
        faiss.write_index(self.index, filepath + ".index")
        with open(filepath + ".pkl", "wb") as f:
            pickle.dump(self.documents, f)

    @classmethod
    def load(cls, filepath: str) -> 'LocalFAISSStore':
        """
        Initializes and builds an index from files stored at the given filepath.
        """
        store = cls()
        index_file = filepath + ".index"
        pkl_file = filepath + ".pkl"
        
        if os.path.exists(index_file) and os.path.exists(pkl_file):
            store.index = faiss.read_index(index_file)
            with open(pkl_file, "rb") as f:
                store.documents = pickle.load(f)
            store.dimension = store.index.d
            
        return store
