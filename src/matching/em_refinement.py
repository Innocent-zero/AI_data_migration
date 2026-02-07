"""
EM-Style Iterative Mapping Refinement
Expectation-Maximization for global mapping consistency
"""

import numpy as np
from typing import Dict, List, Tuple
from collections import defaultdict


class EMRefinementEngine:
    """
    Iteratively refine mappings using EM-style global consistency
    E-step: Measure global fit
    M-step: Adjust confidence based on consistency
    """
    
    def __init__(self, max_iterations=5, convergence_threshold=0.01):
        self.max_iterations = max_iterations
        self.convergence_threshold = convergence_threshold
    
    def refine(self, posterior_matrix: np.ndarray,
              source_cols: List[Dict],
              target_cols: List[Dict],
              initial_assignments: List[Tuple[int, int]]) -> Tuple[np.ndarray, Dict]:
        """
        Apply EM refinement
        
        Returns:
            refined_matrix: np.ndarray
            refinement_log: Dict with iteration history
        """
        refined = posterior_matrix.copy()
        iteration_history = []
        
        for iteration in range(self.max_iterations):
            # E-step: Measure global consistency
            consistency_scores = self._expectation_step(
                refined, source_cols, target_cols, initial_assignments
            )
            
            # M-step: Update confidences
            previous_matrix = refined.copy()
            refined = self._maximization_step(
                refined, consistency_scores
            )
            
            # Track changes
            delta = np.abs(refined - previous_matrix).max()
            iteration_history.append({
                'iteration': iteration + 1,
                'max_delta': float(delta),
                'mean_confidence': float(refined.mean())
            })
            
            # Check convergence
            if delta < self.convergence_threshold:
                break
        
        refinement_log = {
            'iterations': iteration_history,
            'converged': delta < self.convergence_threshold,
            'final_iteration': len(iteration_history)
        }
        
        return refined, refinement_log
    
    def _expectation_step(self, current_matrix: np.ndarray,
                         source_cols: List[Dict],
                         target_cols: List[Dict],
                         assignments: List[Tuple[int, int]]) -> Dict[Tuple[int, int], float]:
        """
        E-step: Compute global consistency score for each mapping
        """
        consistency_scores = {}
        
        # Build assignment map
        assignment_map = {src: tgt for src, tgt in assignments}
        
        for src_idx, tgt_idx in assignments:
            score = 0.0
            
            # 1. Table-level co-occurrence consistency
            source_table = source_cols[src_idx].get('table_name', '')
            target_table = target_cols[tgt_idx].get('table_name', '')
            
            # Count how many other columns from same source table map to same target table
            same_table_mappings = sum(
                1 for s, t in assignments
                if s != src_idx and 
                   source_cols[s].get('table_name') == source_table and
                   target_cols[t].get('table_name') == target_table
            )
            
            if same_table_mappings > 0:
                score += 0.3 * min(1.0, same_table_mappings / 5.0)
            
            # 2. FK-path consistency (statistical, not semantic)
            if source_cols[src_idx].get('foreign_key') and target_cols[tgt_idx].get('foreign_key'):
                # Both are FK-like - check if their targets are also mapped
                score += 0.2
            
            # 3. Cardinality consistency across table
            source_card = source_cols[src_idx].get('cardinality', 0)
            target_card = target_cols[tgt_idx].get('cardinality', 0)
            
            # Check if other mappings from this table have similar cardinality ratios
            card_ratio = min(source_card, target_card) / (max(source_card, target_card) + 1e-9)
            
            similar_ratio_count = 0
            for s, t in assignments:
                if s != src_idx and source_cols[s].get('table_name') == source_table:
                    other_src_card = source_cols[s].get('cardinality', 0)
                    other_tgt_card = target_cols[t].get('cardinality', 0)
                    other_ratio = min(other_src_card, other_tgt_card) / (max(other_src_card, other_tgt_card) + 1e-9)
                    
                    if abs(card_ratio - other_ratio) < 0.3:
                        similar_ratio_count += 1
            
            if similar_ratio_count > 0:
                score += 0.2 * min(1.0, similar_ratio_count / 3.0)
            
            # 4. Non-contradiction check
            # Penalize ONLY if there's conflicting evidence, not missing evidence
            has_contradiction = False
            
            # Check if any other source column with very similar name maps to different table
            source_name = source_cols[src_idx].get('name', '').lower()
            for s, t in assignments:
                if s != src_idx:
                    other_name = source_cols[s].get('name', '').lower()
                    # Very similar names
                    if self._name_similarity(source_name, other_name) > 0.8:
                        other_target_table = target_cols[t].get('table_name', '')
                        if other_target_table != target_table:
                            has_contradiction = True
                            break
            
            if has_contradiction:
                score *= 0.5  # Penalty, not elimination
            else:
                score += 0.3  # Bonus for non-contradiction
            
            consistency_scores[(src_idx, tgt_idx)] = min(1.0, score)
        
        return consistency_scores
    
    def _maximization_step(self, current_matrix: np.ndarray,
                          consistency_scores: Dict[Tuple[int, int], float]) -> np.ndarray:
        """
        M-step: Adjust confidence based on global consistency
        """
        updated = current_matrix.copy()
        
        for (src_idx, tgt_idx), consistency in consistency_scores.items():
            current_conf = current_matrix[src_idx, tgt_idx]
            
            # Boost based on consistency
            if consistency > 0.7:
                boost = 0.1 * consistency
                updated[src_idx, tgt_idx] = min(0.99, current_conf + boost)
            elif consistency > 0.4:
                boost = 0.05 * consistency
                updated[src_idx, tgt_idx] = min(0.99, current_conf + boost)
            # NO penalty for low consistency - only missing boost
        
        return updated
    
    def _name_similarity(self, name1: str, name2: str) -> float:
        """Simple name similarity"""
        if name1 == name2:
            return 1.0
        
        # Jaccard similarity on character n-grams
        set1 = set(name1[i:i+2] for i in range(len(name1)-1))
        set2 = set(name2[i:i+2] for i in range(len(name2)-1))
        
        if not set1 or not set2:
            return 0.0
        
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        
        return intersection / union if union > 0 else 0.0