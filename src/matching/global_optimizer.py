"""
Global Constraint Optimizer
Maximum weight bipartite matching with MDL constraints
"""

import numpy as np
from typing import List, Dict, Tuple

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:
    # Fallback greedy implementation
    def linear_sum_assignment(cost_matrix, maximize=False):
        """Greedy approximation of Hungarian algorithm"""
        if maximize:
            cost_matrix = -cost_matrix
        
        n_rows, n_cols = cost_matrix.shape
        row_ind = []
        col_ind = []
        used_cols = set()
        
        for i in range(n_rows):
            best_j = None
            best_cost = float('inf')
            for j in range(n_cols):
                if j not in used_cols and cost_matrix[i, j] < best_cost:
                    best_cost = cost_matrix[i, j]
                    best_j = j
            
            if best_j is not None:
                row_ind.append(i)
                col_ind.append(best_j)
                used_cols.add(best_j)
        
        return np.array(row_ind), np.array(col_ind)


class GlobalOptimizer:
    """Global optimization for column matching"""
    
    def __init__(self, allow_one_to_many: bool = False):
        self.allow_one_to_many = allow_one_to_many
    
    def optimize(self, cost_matrix: np.ndarray, 
                 source_cols: List[Dict], 
                 target_cols: List[Dict]) -> List[Tuple[int, int]]:
        """
        Find globally optimal assignment
        
        Args:
            cost_matrix: (n_source, n_target) matrix of costs (higher = better)
            source_cols: List of source column dicts
            target_cols: List of target column dicts
        
        Returns:
            List of (source_idx, target_idx) pairs
        """
        n_source, n_target = cost_matrix.shape
        
        # Standard one-to-one matching
        row_ind, col_ind = linear_sum_assignment(cost_matrix, maximize=True)
        
        assignments = list(zip(row_ind, col_ind))
        
        # Filter low-quality matches (threshold)
        filtered_assignments = []
        for src_idx, tgt_idx in assignments:
            if cost_matrix[src_idx, tgt_idx] > 0.05:  # Lowered threshold
                filtered_assignments.append((src_idx, tgt_idx))
        
        # MDL-based one-to-many expansion (if enabled)
        if self.allow_one_to_many:
            filtered_assignments = self._expand_one_to_many(
                filtered_assignments, cost_matrix, source_cols, target_cols
            )
        
        return filtered_assignments
    
    def _expand_one_to_many(self, base_assignments: List[Tuple[int, int]],
                           cost_matrix: np.ndarray,
                           source_cols: List[Dict],
                           target_cols: List[Dict]) -> List[Tuple[int, int]]:
        """
        Allow one-to-many if MDL score improves
        
        MDL: model complexity vs. data fit tradeoff
        """
        assigned_targets = {tgt_idx for _, tgt_idx in base_assignments}
        expanded = list(base_assignments)
        
        for src_idx in range(cost_matrix.shape[0]):
            # Find additional high-scoring targets
            candidates = []
            for tgt_idx in range(cost_matrix.shape[1]):
                if tgt_idx in assigned_targets:
                    continue
                
                score = cost_matrix[src_idx, tgt_idx]
                if score > 0.7:  # High confidence threshold
                    candidates.append((tgt_idx, score))
            
            # Sort by score
            candidates.sort(key=lambda x: x[1], reverse=True)
            
            # Add if MDL improves (simplified: allow max 2 targets per source)
            for tgt_idx, score in candidates[:1]:
                mdl_benefit = self._compute_mdl_benefit(
                    src_idx, tgt_idx, score, source_cols, target_cols
                )
                
                if mdl_benefit > 0:
                    expanded.append((src_idx, tgt_idx))
                    assigned_targets.add(tgt_idx)
        
        return expanded
    
    def _compute_mdl_benefit(self, src_idx: int, tgt_idx: int, score: float,
                            source_cols: List[Dict], target_cols: List[Dict]) -> float:
        """
        Compute MDL benefit of adding this mapping
        
        Simplified: benefit = score - complexity_penalty
        """
        complexity_penalty = 0.1  # Each additional mapping increases model complexity
        
        # Benefit from data fit
        data_fit = score
        
        # Penalty from model complexity
        mdl_score = data_fit - complexity_penalty
        
        return mdl_score