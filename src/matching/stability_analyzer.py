"""
Stability-Based Risk Scorer
Enhanced bootstrap with coefficient of variation
"""

import numpy as np
from typing import List, Dict, Tuple
from collections import defaultdict


class StabilityRiskAnalyzer:
    """Assess mapping stability via bootstrap resampling with CV metric"""
    
    def __init__(self, n_bootstrap: int = 10, subsample_ratio: float = 0.8):
        self.n_bootstrap = n_bootstrap
        self.subsample_ratio = subsample_ratio
    
    def analyze_stability(self, 
                         source_cols: List[Dict],
                         target_cols: List[Dict],
                         score_function,
                         optimizer) -> Dict[Tuple[int, int], Dict]:
        """
        Perform bootstrap stability analysis with enhanced metrics
        
        Args:
            source_cols: List of source column metadata
            target_cols: List of target column metadata
            score_function: Function that computes cost matrix
            optimizer: GlobalOptimizer instance
        
        Returns:
            Dict mapping (src_idx, tgt_idx) -> {
                "stability_score": float,
                "variance": float,
                "coefficient_of_variation": float,
                "risk_level": str
            }
        """
        n_source = len(source_cols)
        assignment_counts = defaultdict(int)
        assignment_scores = defaultdict(list)
        
        # Bootstrap iterations
        for iteration in range(self.n_bootstrap):
            # Sample row indices
            sample_size = int(n_source * self.subsample_ratio)
            sampled_indices = np.random.choice(n_source, size=sample_size, replace=False)
            
            # Compute scores for sampled subset
            sampled_source = [source_cols[i] for i in sampled_indices]
            cost_matrix_sample = score_function(sampled_source, target_cols)
            
            # Optimize
            assignments_sample = optimizer.optimize(cost_matrix_sample, sampled_source, target_cols)
            
            # Map back to original indices and track scores
            for local_src_idx, tgt_idx in assignments_sample:
                original_src_idx = sampled_indices[local_src_idx]
                assignment_counts[(original_src_idx, tgt_idx)] += 1
                assignment_scores[(original_src_idx, tgt_idx)].append(
                    cost_matrix_sample[local_src_idx, tgt_idx]
                )
        
        # Compute full assignment (baseline)
        full_cost_matrix = score_function(source_cols, target_cols)
        full_assignments = optimizer.optimize(full_cost_matrix, source_cols, target_cols)
        
        # Analyze stability for each mapping
        stability_results = {}
        
        for src_idx, tgt_idx in full_assignments:
            count = assignment_counts.get((src_idx, tgt_idx), 0)
            frequency = count / self.n_bootstrap
            
            # Get score distribution
            scores = assignment_scores.get((src_idx, tgt_idx), [])
            
            if len(scores) > 0:
                mean_score = np.mean(scores)
                std_score = np.std(scores)
                # Coefficient of variation
                cv = std_score / (mean_score + 1e-10)
            else:
                mean_score = 0.0
                std_score = 0.0
                cv = 1.0
            
            # Compute variance (how often assigned to different targets)
            target_distribution = defaultdict(int)
            for (s_idx, t_idx), cnt in assignment_counts.items():
                if s_idx == src_idx:
                    target_distribution[t_idx] = cnt
            
            entropy_variance = self._compute_variance(target_distribution)
            
            # ENHANCED STABILITY SCORE
            # Penalize high CV (unstable scores)
            # Boost high frequency (consistently selected)
            stability_base = frequency
            cv_penalty = max(0, 1.0 - cv)
            stability_score = stability_base * (0.7 + 0.3 * cv_penalty)
            
            # Risk level based on stability and CV
            if stability_score >= 0.8 and cv < 0.3:
                risk_level = "low"
            elif stability_score >= 0.5 and cv < 0.6:
                risk_level = "medium"
            else:
                risk_level = "high"
            
            stability_results[(src_idx, tgt_idx)] = {
                "stability_score": float(stability_score),
                "variance": float(entropy_variance),
                "coefficient_of_variation": float(cv),
                "risk_level": risk_level,
                "bootstrap_frequency": int(count),
                "mean_score": float(mean_score)
            }
        
        return stability_results
    
    def _compute_variance(self, target_distribution: Dict[int, int]) -> float:
        """Compute variance in target assignments"""
        if not target_distribution:
            return 0.0
        
        counts = np.array(list(target_distribution.values()))
        total = counts.sum()
        
        if total == 0:
            return 0.0
        
        probs = counts / total
        variance = float(np.var(probs))
        
        return variance