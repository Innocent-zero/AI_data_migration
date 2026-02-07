"""
Soft Bipartite Matching for Recall Expansion
Recovers valid mappings dropped due to strict constraints
Uses soft penalties instead of hard exclusion
"""

import numpy as np
from typing import Dict, List, Tuple
from collections import defaultdict


class SoftBipartiteExpander:
    """
    Recall expansion via soft bipartite matching
    Allows multiple candidates initially, converges to one-to-one preference
    """
    
    def __init__(self, expansion_threshold=0.35):
        self.expansion_threshold = expansion_threshold
    
    def expand_recall(self, posterior_matrix: np.ndarray,
                     current_assignments: List[Tuple[int, int]],
                     source_cols: List[Dict],
                     target_cols: List[Dict]) -> Tuple[List[Tuple[int, int]], Dict]:
        """
        Expand recall by recovering dropped mappings
        
        Returns:
            expanded_assignments: List of (src_idx, tgt_idx)
            expansion_log: Dict with recovery statistics
        """
        n_source, n_target = posterior_matrix.shape
        
        # Track currently assigned targets
        assigned_targets = {tgt for _, tgt in current_assignments}
        assigned_sources = {src for src, _ in current_assignments}
        
        recovered_mappings = []
        recovery_reasons = {}
        
        # Find unmapped sources
        for src_idx in range(n_source):
            if src_idx in assigned_sources:
                continue
            
            # Find best unmapped target
            candidates = []
            for tgt_idx in range(n_target):
                score = posterior_matrix[src_idx, tgt_idx]
                
                # Relaxed threshold for recovery
                if score >= self.expansion_threshold:
                    # Soft penalty if target already assigned
                    penalty = 0.0
                    if tgt_idx in assigned_targets:
                        penalty = 0.2  # Soft penalty, not exclusion
                    
                    adjusted_score = score - penalty
                    
                    if adjusted_score > self.expansion_threshold:
                        candidates.append((tgt_idx, adjusted_score, penalty))
            
            # Take best candidate
            if candidates:
                candidates.sort(key=lambda x: x[1], reverse=True)
                best_tgt, best_score, penalty = candidates[0]
                
                # Recovery criteria
                recovery_reason = []
                
                # 1. Value similarity despite name mismatch
                signal_match = self._check_value_similarity(
                    src_idx, best_tgt, source_cols, target_cols
                )
                if signal_match:
                    recovery_reason.append("value_similarity")
                
                # 2. Statistical consistency
                if penalty == 0:  # Unmapped target
                    recovery_reason.append("unmapped_target")
                
                # 3. Threshold proximity
                if best_score > 0.5:
                    recovery_reason.append("moderate_confidence")
                
                if recovery_reason:
                    recovered_mappings.append((src_idx, best_tgt))
                    recovery_reasons[(src_idx, best_tgt)] = {
                        'score': float(best_score),
                        'penalty': float(penalty),
                        'reasons': recovery_reason
                    }
                    
                    assigned_targets.add(best_tgt)
        
        # Combine with original assignments
        expanded_assignments = current_assignments + recovered_mappings
        
        expansion_log = {
            'recovered_count': len(recovered_mappings),
            'original_count': len(current_assignments),
            'expansion_rate': len(recovered_mappings) / max(1, len(current_assignments)),
            'recovery_reasons': recovery_reasons
        }
        
        return expanded_assignments, expansion_log
    
    def _check_value_similarity(self, src_idx: int, tgt_idx: int,
                                source_cols: List[Dict],
                                target_cols: List[Dict]) -> bool:
        """Check if columns have value similarity despite name difference"""
        
        source_card = source_cols[src_idx].get('cardinality', 0)
        target_card = target_cols[tgt_idx].get('cardinality', 0)
        
        # Cardinality match
        if source_card > 0 and target_card > 0:
            ratio = min(source_card, target_card) / max(source_card, target_card)
            if ratio > 0.7:
                return True
        
        # Null pattern match
        source_null = source_cols[src_idx].get('null_percentage', 0)
        target_null = target_cols[tgt_idx].get('null_percentage', 0)
        
        if abs(source_null - target_null) < 10:
            return True
        
        # Sample value overlap (if available)
        source_samples = set(source_cols[src_idx].get('sample_values', [])[:20])
        target_samples = set(target_cols[tgt_idx].get('sample_values', [])[:20])
        
        if source_samples and target_samples:
            overlap = len(source_samples & target_samples)
            if overlap > 5:
                return True
        
        return False