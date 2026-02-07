"""
Value Distribution Similarity Signal
"""

import numpy as np
from typing import Dict, List

try:
    from scipy.stats import wasserstein_distance
except ImportError:
    # Fallback implementation
    def wasserstein_distance(u, v):
        """Simple Wasserstein distance approximation"""
        u_sorted = np.sort(u)
        v_sorted = np.sort(v)
        n = min(len(u_sorted), len(v_sorted))
        return float(np.mean(np.abs(u_sorted[:n] - v_sorted[:n])))


class ValueDistributionScore:
    """Statistical distribution similarity using Wasserstein distance"""
    
    def score(self, source_col: Dict, target_col: Dict) -> Dict:
        """
        Returns:
            score: float (0-1)
            confidence: float (0-1)
            explainable_features: dict
        """
        source_values = source_col.get('sample_values', [])
        target_values = target_col.get('sample_values', [])
        
        # Filter numeric values
        source_numeric = self._extract_numeric(source_values)
        target_numeric = self._extract_numeric(target_values)
        
        if len(source_numeric) < 5 or len(target_numeric) < 5:
            # Insufficient data - use cardinality similarity
            return self._cardinality_fallback(source_col, target_col)
        
        # Normalize to [0, 1]
        source_norm = self._normalize(source_numeric)
        target_norm = self._normalize(target_numeric)
        
        # Wasserstein distance (lower is better)
        w_dist = wasserstein_distance(source_norm, target_norm)
        
        # Convert to similarity score
        score = max(0.0, 1.0 - w_dist)
        
        # Confidence based on sample size
        min_samples = min(len(source_numeric), len(target_numeric))
        confidence = min(1.0, min_samples / 50.0)
        
        return {
            "score": float(score),
            "confidence": float(confidence),
            "explainable_features": {
                "wasserstein_distance": float(w_dist),
                "source_samples": len(source_numeric),
                "target_samples": len(target_numeric),
                "distribution_similarity": "high" if score > 0.7 else "medium" if score > 0.4 else "low"
            }
        }
    
    def _extract_numeric(self, values: List) -> np.ndarray:
        """Extract numeric values from mixed list"""
        numeric = []
        for v in values:
            if v is None:
                continue
            try:
                numeric.append(float(v))
            except (ValueError, TypeError):
                pass
        return np.array(numeric) if numeric else np.array([])
    
    def _normalize(self, arr: np.ndarray) -> np.ndarray:
        """Normalize array to [0, 1]"""
        if len(arr) == 0:
            return arr
        min_val = arr.min()
        max_val = arr.max()
        if max_val == min_val:
            return np.ones_like(arr) * 0.5
        return (arr - min_val) / (max_val - min_val)
    
    def _cardinality_fallback(self, source_col: Dict, target_col: Dict) -> Dict:
        """Fallback to cardinality comparison"""
        source_card = source_col.get('cardinality', 0)
        target_card = target_col.get('cardinality', 0)
        
        if source_card == 0 or target_card == 0:
            return {
                "score": 0.5,
                "confidence": 0.3,
                "explainable_features": {
                    "method": "cardinality_fallback",
                    "reason": "insufficient_numeric_samples"
                }
            }
        
        # Cardinality ratio similarity
        ratio = min(source_card, target_card) / max(source_card, target_card)
        
        return {
            "score": float(ratio),
            "confidence": 0.6,
            "explainable_features": {
                "method": "cardinality_fallback",
                "source_cardinality": source_card,
                "target_cardinality": target_card,
                "ratio": float(ratio)
            }
        }