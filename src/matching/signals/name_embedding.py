"""
Name Embedding Similarity Signal
"""

import numpy as np
from typing import Dict
import hashlib


class StubEmbedder:
    """Stub embedder for offline mode with token-based similarity"""
    
    def encode(self, texts):
        """Create deterministic embeddings from text"""
        embeddings = []
        for text in texts:
            # Tokenize and create bag-of-words embedding
            tokens = set(text.lower().replace('.', ' ').replace('_', ' ').split())
            
            # Create embedding from tokens
            emb = np.zeros(384)
            for i, token in enumerate(sorted(tokens)):
                hash_val = int(hashlib.md5(token.encode()).hexdigest(), 16)
                emb[hash_val % 384] += 1.0
            
            # Normalize
            norm = np.linalg.norm(emb)
            if norm > 0:
                emb = emb / norm
            
            embeddings.append(emb)
        return np.array(embeddings)


class NameEmbeddingScore:
    """Semantic similarity using name embeddings"""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        self.model = StubEmbedder()
    
    def score(self, source_col: Dict, target_col: Dict) -> Dict:
        """
        Returns:
            score: float (0-1)
            confidence: float (0-1)
            explainable_features: dict
        """
        source_name = f"{source_col['table_name']}.{source_col['name']}"
        target_name = f"{target_col['table_name']}.{target_col['name']}"
        
        # Encode names
        source_emb = self.model.encode([source_name])[0]
        target_emb = self.model.encode([target_name])[0]
        
        # Cosine similarity
        similarity = np.dot(source_emb, target_emb) / (
            np.linalg.norm(source_emb) * np.linalg.norm(target_emb)
        )
        
        # Confidence based on embedding magnitude stability
        conf_source = min(1.0, np.linalg.norm(source_emb) / 10.0)
        conf_target = min(1.0, np.linalg.norm(target_emb) / 10.0)
        confidence = (conf_source + conf_target) / 2.0
        
        return {
            "score": float(max(0.0, min(1.0, similarity))),
            "confidence": float(confidence),
            "explainable_features": {
                "source_name": source_name,
                "target_name": target_name,
                "embedding_similarity": float(similarity)
            }
        }