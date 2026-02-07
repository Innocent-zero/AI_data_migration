"""
Key Pattern Heuristic Signal
"""

import re
from typing import Dict


class KeyPatternScore:
    """Pattern-based matching for common column naming conventions"""
    
    def __init__(self):
        # Pattern categories with weights
        self.patterns = {
            'primary_key': [r'.*_id$', r'^id$', r'.*_pk$'],
            'foreign_key': [r'.*_id$', r'.*_fk$'],
            'temporal': [r'.*_date$', r'.*_time$', r'.*_at$', r'created', r'updated', r'modified'],
            'monetary': [r'.*_price$', r'.*_cost$', r'.*_amount$', r'.*_fee$', r'.*_total$'],
            'identifier': [r'.*_code$', r'.*_number$', r'.*_num$'],
            'name': [r'.*_name$', r'^name$', r'.*_title$'],
            'status': [r'.*_status$', r'.*_state$', r'.*_flag$'],
            'measurement': [r'.*_count$', r'.*_quantity$', r'.*_qty$', r'.*_size$']
        }
    
    def score(self, source_col: Dict, target_col: Dict) -> Dict:
        """
        Returns:
            score: float (0-1)
            confidence: float (0-1)
            explainable_features: dict
        """
        source_name = source_col['name'].lower()
        target_name = target_col['name'].lower()
        
        # Check exact name match
        if source_name == target_name:
            return {
                "score": 1.0,
                "confidence": 1.0,
                "explainable_features": {
                    "match_type": "exact_name",
                    "source_name": source_name,
                    "target_name": target_name
                }
            }
        
        # Check pattern categories
        source_category = self._get_category(source_name)
        target_category = self._get_category(target_name)
        
        if source_category and target_category:
            if source_category == target_category:
                score = 0.85
                confidence = 0.9
                match_type = f"same_category_{source_category}"
            else:
                score = 0.3
                confidence = 0.6
                match_type = "different_categories"
        elif source_category or target_category:
            score = 0.5
            confidence = 0.5
            match_type = "partial_category_match"
        else:
            # No pattern match - use substring overlap
            overlap = self._substring_overlap(source_name, target_name)
            score = overlap
            confidence = 0.4
            match_type = "substring_overlap"
        
        # Boost for key column alignment
        if source_col.get('primary_key') and target_col.get('primary_key'):
            score = min(1.0, score + 0.15)
            confidence = min(1.0, confidence + 0.1)
            match_type += "_pk_alignment"
        elif source_col.get('foreign_key') and target_col.get('foreign_key'):
            score = min(1.0, score + 0.1)
            confidence = min(1.0, confidence + 0.05)
            match_type += "_fk_alignment"
        
        return {
            "score": float(score),
            "confidence": float(confidence),
            "explainable_features": {
                "match_type": match_type,
                "source_category": source_category or "none",
                "target_category": target_category or "none",
                "source_is_pk": source_col.get('primary_key', False),
                "target_is_pk": target_col.get('primary_key', False)
            }
        }
    
    def _get_category(self, column_name: str) -> str:
        """Get pattern category for column name"""
        for category, patterns in self.patterns.items():
            for pattern in patterns:
                if re.match(pattern, column_name):
                    return category
        return None
    
    def _substring_overlap(self, s1: str, s2: str) -> float:
        """Calculate substring overlap score"""
        if not s1 or not s2:
            return 0.0
        
        # Longest common substring
        m, n = len(s1), len(s2)
        lcs_matrix = [[0] * (n + 1) for _ in range(m + 1)]
        longest = 0
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if s1[i - 1] == s2[j - 1]:
                    lcs_matrix[i][j] = lcs_matrix[i - 1][j - 1] + 1
                    longest = max(longest, lcs_matrix[i][j])
        
        # Normalize by average length
        avg_len = (len(s1) + len(s2)) / 2.0
        return longest / avg_len if avg_len > 0 else 0.0