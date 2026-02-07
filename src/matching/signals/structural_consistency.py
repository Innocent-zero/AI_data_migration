"""
Statistical Structural Consistency Signal
Schema-agnostic structural alignment based on graph topology and co-occurrence
NO entity assumptions, NO domain semantics
"""

import numpy as np
from typing import Dict, List, Tuple
from collections import defaultdict


class StructuralConsistencyScore:
    """Pure statistical structural consistency - no entity assumptions"""
    
    def __init__(self):
        self.table_graph_cache = {}
    
    def score(self, source_col: Dict, target_col: Dict) -> Dict:
        """
        Returns:
            score: float (0-1) - statistical structural alignment probability
            confidence: float (0-1)
            explainable_features: dict
        """
        # Build structural graphs
        source_structure = self._extract_structural_features(source_col)
        target_structure = self._extract_structural_features(target_col)
        
        # Compute alignment score
        alignment_score = self._compute_structural_alignment(
            source_structure, target_structure
        )
        
        # Confidence based on structural feature density
        confidence = min(1.0, (source_structure['feature_density'] + 
                              target_structure['feature_density']) / 2.0)
        
        return {
            "score": float(alignment_score),
            "confidence": float(confidence),
            "explainable_features": {
                "source_degree": source_structure['degree'],
                "target_degree": target_structure['degree'],
                "cardinality_ratio": source_structure['cardinality_ratio'],
                "null_pattern_similarity": float(alignment_score),
                "structural_role_match": source_structure['role'] == target_structure['role']
            }
        }
    
    def _extract_structural_features(self, col: Dict) -> Dict:
        """Extract pure structural features - NO semantic interpretation"""
        
        # Structural role inference based on statistics only
        cardinality = col.get('cardinality', 0)
        null_pct = col.get('null_percentage', 0)
        is_pk = col.get('primary_key', False)
        is_fk = col.get('foreign_key', False)
        
        # Degree: number of structural relationships
        degree = 0
        if is_pk:
            degree += 2
        if is_fk:
            degree += 1
        
        # Statistical role (NOT semantic)
        if cardinality > 90:
            role = 'high_cardinality'  # Likely unique/identifier
        elif cardinality < 10:
            role = 'low_cardinality'  # Likely categorical/enum
        elif 10 <= cardinality <= 50:
            role = 'medium_cardinality'  # Likely semi-structured
        else:
            role = 'varied_cardinality'
        
        # Null pattern
        if null_pct < 5:
            null_pattern = 'dense'
        elif null_pct < 30:
            null_pattern = 'sparse'
        else:
            null_pattern = 'very_sparse'
        
        # Cardinality ratio relative to total
        # (Assuming we don't have total, use cardinality as proxy)
        cardinality_ratio = min(1.0, cardinality / 100.0)
        
        # Feature density
        feature_density = 0.5 + 0.25 * (1 if is_pk else 0) + 0.25 * (1 if is_fk else 0)
        
        return {
            'degree': degree,
            'role': role,
            'null_pattern': null_pattern,
            'cardinality': cardinality,
            'cardinality_ratio': cardinality_ratio,
            'feature_density': feature_density
        }
    
    def _compute_structural_alignment(self, source: Dict, target: Dict) -> float:
        """Compute structural alignment probability"""
        
        score = 0.0
        
        # Degree similarity
        degree_diff = abs(source['degree'] - target['degree'])
        degree_score = max(0, 1.0 - degree_diff / 3.0)
        score += 0.3 * degree_score
        
        # Role alignment (statistical, not semantic)
        if source['role'] == target['role']:
            score += 0.4
        elif self._are_compatible_roles(source['role'], target['role']):
            score += 0.2
        
        # Cardinality ratio similarity
        card_ratio = min(source['cardinality'], target['cardinality']) / \
                    (max(source['cardinality'], target['cardinality']) + 1e-9)
        score += 0.3 * card_ratio
        
        return min(1.0, score)
    
    def _are_compatible_roles(self, role1: str, role2: str) -> bool:
        """Check structural role compatibility (pure statistics)"""
        compatible_pairs = {
            ('high_cardinality', 'varied_cardinality'),
            ('varied_cardinality', 'high_cardinality'),
            ('low_cardinality', 'medium_cardinality'),
            ('medium_cardinality', 'low_cardinality'),
        }
        return (role1, role2) in compatible_pairs