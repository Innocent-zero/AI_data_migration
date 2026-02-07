"""
Mutual Information Signal
"""

import numpy as np
from typing import Dict, List


def mutual_info_score(x, y):
    """Simple mutual information calculation"""
    # Simplified MI calculation
    x_unique = np.unique(x)
    y_unique = np.unique(y)
    
    mi = 0.0
    n = len(x)
    
    for xi in x_unique:
        for yi in y_unique:
            pxy = np.sum((x == xi) & (y == yi)) / n
            px = np.sum(x == xi) / n
            py = np.sum(y == yi) / n
            
            if pxy > 0:
                mi += pxy * np.log2(pxy / (px * py + 1e-10))
    
    return max(0.0, mi)


class MutualInformationScore:
    """Mutual information between column value distributions"""
    
    def score(self, source_col: Dict, target_col: Dict) -> Dict:
        """
        Returns:
            score: float (0-1)
            confidence: float (0-1)
            explainable_features: dict
        """
        source_values = source_col.get('sample_values', [])
        target_values = target_col.get('sample_values', [])
        
        # Need equal-length aligned samples
        min_len = min(len(source_values), len(target_values))
        
        if min_len < 10:
            return {
                "score": 0.5,
                "confidence": 0.2,
                "explainable_features": {
                    "reason": "insufficient_samples",
                    "sample_count": min_len
                }
            }
        
        # Discretize values
        source_discrete = self._discretize(source_values[:min_len])
        target_discrete = self._discretize(target_values[:min_len])
        
        # Calculate MI
        mi = mutual_info_score(source_discrete, target_discrete)
        
        # Normalize by max possible MI (min entropy)
        source_entropy = self._entropy(source_discrete)
        target_entropy = self._entropy(target_discrete)
        max_mi = min(source_entropy, target_entropy)
        
        if max_mi > 0:
            normalized_mi = mi / max_mi
        else:
            normalized_mi = 0.0
        
        # Confidence based on sample size and entropy
        confidence = min(1.0, min_len / 100.0) * min(1.0, max_mi / 2.0)
        
        return {
            "score": float(min(1.0, normalized_mi)),
            "confidence": float(max(0.3, confidence)),
            "explainable_features": {
                "mutual_information": float(mi),
                "normalized_mi": float(normalized_mi),
                "source_entropy": float(source_entropy),
                "target_entropy": float(target_entropy)
            }
        }
    
    def _discretize(self, values: List) -> np.ndarray:
        """Discretize values into bins"""
        discrete = []
        for v in values:
            if v is None:
                discrete.append(-1)
            elif isinstance(v, (int, float)):
                # Numeric: bin into 10 categories
                discrete.append(hash(str(int(v))) % 10)
            else:
                # Categorical: hash to int
                discrete.append(hash(str(v)) % 100)
        return np.array(discrete)
    
    def _entropy(self, arr: np.ndarray) -> float:
        """Calculate Shannon entropy"""
        _, counts = np.unique(arr, return_counts=True)
        probs = counts / counts.sum()
        return float(-np.sum(probs * np.log2(probs + 1e-10)))