"""
Datatype Compatibility Signal
"""

from typing import Dict


class DatatypeCompatibilityScore:
    """Type compatibility scoring with conversion cost"""
    
    def __init__(self):
        self.type_groups = {
            'integer': ['INT', 'INTEGER', 'BIGINT', 'SMALLINT', 'TINYINT'],
            'float': ['FLOAT', 'REAL', 'DOUBLE', 'NUMERIC', 'DECIMAL'],
            'text': ['VARCHAR', 'TEXT', 'CHAR', 'STRING', 'CLOB'],
            'temporal': ['DATE', 'DATETIME', 'TIMESTAMP', 'TIME'],
            'boolean': ['BOOL', 'BOOLEAN', 'BIT']
        }
        
        # Compatibility matrix (score, confidence)
        self.compatibility = {
            ('integer', 'integer'): (1.0, 1.0),
            ('integer', 'float'): (0.9, 0.95),
            ('integer', 'text'): (0.4, 0.7),
            ('float', 'float'): (1.0, 1.0),
            ('float', 'integer'): (0.3, 0.6),  # Lossy
            ('float', 'text'): (0.4, 0.7),
            ('text', 'text'): (1.0, 1.0),
            ('text', 'integer'): (0.2, 0.5),
            ('text', 'float'): (0.2, 0.5),
            ('text', 'temporal'): (0.5, 0.6),
            ('temporal', 'temporal'): (1.0, 1.0),
            ('temporal', 'text'): (0.6, 0.7),
            ('temporal', 'integer'): (0.1, 0.3),
            ('boolean', 'boolean'): (1.0, 1.0),
            ('boolean', 'integer'): (0.7, 0.8),
            ('boolean', 'text'): (0.5, 0.7),
        }
    
    def _get_type_group(self, data_type: str) -> str:
        """Map SQL type to group"""
        dtype_upper = data_type.upper()
        for group, types in self.type_groups.items():
            if any(t in dtype_upper for t in types):
                return group
        return 'unknown'
    
    def score(self, source_col: Dict, target_col: Dict) -> Dict:
        """
        Returns:
            score: float (0-1)
            confidence: float (0-1)
            explainable_features: dict
        """
        source_type = self._get_type_group(source_col['data_type'])
        target_type = self._get_type_group(target_col['data_type'])
        
        # Exact match
        if source_col['data_type'].upper() == target_col['data_type'].upper():
            return {
                "score": 1.0,
                "confidence": 1.0,
                "explainable_features": {
                    "source_type": source_col['data_type'],
                    "target_type": target_col['data_type'],
                    "type_match": "exact"
                }
            }
        
        # Group compatibility
        key = (source_type, target_type)
        reverse_key = (target_type, source_type)
        
        if key in self.compatibility:
            score, confidence = self.compatibility[key]
        elif reverse_key in self.compatibility:
            score, confidence = self.compatibility[reverse_key]
            score *= 0.9  # Slight penalty for reverse
        else:
            score, confidence = 0.1, 0.3
        
        return {
            "score": float(score),
            "confidence": float(confidence),
            "explainable_features": {
                "source_type": source_type,
                "target_type": target_type,
                "compatibility_level": "high" if score > 0.7 else "medium" if score > 0.4 else "low"
            }
        }