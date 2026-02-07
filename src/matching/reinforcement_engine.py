"""
Confidence Reinforcement Layer
Detects consistently strong but under-confident mappings
Applies positive evidence accumulation
INCLUDES relational table-pair reinforcement
"""

import numpy as np
from typing import Dict, List, Tuple
from collections import defaultdict


class ConfidenceReinforcementEngine:
    """
    Post-fusion, pre-constraint confidence boost for strong evidence
    NO hard overrides, fully explainable
    """
    
    def __init__(self,
                 min_boost=0.05,
                 max_boost=0.25,
                 table_pair_boost=0.08,
                 min_table_links=2):
        self.min_boost = min_boost
        self.max_boost = max_boost
        self.table_pair_boost = table_pair_boost
        self.min_table_links = min_table_links
    
    def reinforce(self, posterior_matrix: np.ndarray,
                 signal_details: List[List[Dict]],
                 source_cols: List[Dict],
                 target_cols: List[Dict]) -> Tuple[np.ndarray, Dict]:
        """
        Apply confidence reinforcement
        
        Returns:
            reinforced_matrix: np.ndarray
            reinforcement_log: Dict mapping (src_idx, tgt_idx) -> explanation
        """
        n_source, n_target = posterior_matrix.shape
        reinforced = posterior_matrix.copy()
        reinforcement_log = {}
        
        # ---------- TABLE-PAIR RELATIONAL EVIDENCE ----------
        table_pair_strength = self._compute_table_pair_strength(
            posterior_matrix, source_cols, target_cols
        )
        
        for src_idx in range(n_source):
            for tgt_idx in range(n_target):
                base_score = posterior_matrix[src_idx, tgt_idx]
                
                # Only reinforce mappings with moderate-to-high base scores
                if base_score < 0.4:
                    continue
                
                boost, reasons = self._compute_reinforcement(
                    src_idx, tgt_idx,
                    posterior_matrix, signal_details,
                    source_cols, target_cols,
                    table_pair_strength
                )
                
                if boost > 0:
                    new_score = min(0.99, base_score + boost)
                    reinforced[src_idx, tgt_idx] = new_score
                    
                    reinforcement_log[(src_idx, tgt_idx)] = {
                        'base_score': float(base_score),
                        'boost': float(boost),
                        'new_score': float(new_score),
                        'reasons': reasons
                    }
        
        return reinforced, reinforcement_log
    
    # ------------------------------------------------------------------
    # RELATIONAL TABLE-PAIR EVIDENCE
    # ------------------------------------------------------------------
    def _compute_table_pair_strength(self,
                                     posterior_matrix: np.ndarray,
                                     source_cols: List[Dict],
                                     target_cols: List[Dict]) -> Dict[Tuple[str, str], int]:
        """
        Counts strong mappings between table pairs
        """
        table_links = defaultdict(int)
        
        n_source, n_target = posterior_matrix.shape
        for i in range(n_source):
            for j in range(n_target):
                if posterior_matrix[i, j] >= 0.6:
                    s_table = source_cols[i]['table_name']
                    t_table = target_cols[j]['table_name']
                    table_links[(s_table, t_table)] += 1
        
        return table_links
    
    # ------------------------------------------------------------------
    # MAIN BOOST COMPUTATION
    # ------------------------------------------------------------------
    def _compute_reinforcement(self, src_idx: int, tgt_idx: int,
                               posterior_matrix: np.ndarray,
                               signal_details: List[List[Dict]],
                               source_cols: List[Dict],
                               target_cols: List[Dict],
                               table_pair_strength: Dict) -> Tuple[float, List[str]]:
        """Compute reinforcement boost and reasons"""
        
        boost = 0.0
        reasons = []
        
        # 1. Signal dominance
        signal_scores = signal_details[src_idx][tgt_idx]
        high_signal_count = sum(
            1 for result in signal_scores.values()
            if result.get('score', 0) > 0.7
        )
        
        if high_signal_count >= 4:
            boost += 0.10
            reasons.append(f"signal_dominance_{high_signal_count}")
        elif high_signal_count == 3:
            boost += 0.05
            reasons.append("signal_consensus")
        
        # 2. Mutual best-match symmetry
        source_best = np.argmax(posterior_matrix[src_idx, :])
        target_best = np.argmax(posterior_matrix[:, tgt_idx])
        
        if source_best == tgt_idx and target_best == src_idx:
            boost += 0.12
            reasons.append("mutual_best_match")
        elif source_best == tgt_idx:
            boost += 0.06
            reasons.append("source_best_match")
        
        # 3. Isolation gap
        row = posterior_matrix[src_idx, :]
        sorted_row = np.sort(row)[::-1]
        if len(sorted_row) > 1:
            gap = sorted_row[0] - sorted_row[1]
            if gap > 0.3:
                boost += 0.08
                reasons.append("strong_isolation_gap")
            elif gap > 0.2:
                boost += 0.04
                reasons.append("moderate_isolation_gap")
        
        # 4. Cardinality alignment
        s_card = source_cols[src_idx].get('cardinality', 0)
        t_card = target_cols[tgt_idx].get('cardinality', 0)
        
        if s_card > 0 and t_card > 0:
            ratio = min(s_card, t_card) / max(s_card, t_card)
            if ratio > 0.8:
                boost += 0.05
                reasons.append("cardinality_alignment")
        
        # 5. Null-pattern similarity
        s_null = source_cols[src_idx].get('null_percentage', 0)
        t_null = target_cols[tgt_idx].get('null_percentage', 0)
        
        if abs(s_null - t_null) < 5:
            boost += 0.04
            reasons.append("null_pattern_similarity")
        
        # 6. TABLE-PAIR RELATIONAL BOOST (NEW)
        s_table = source_cols[src_idx]['table_name']
        t_table = target_cols[tgt_idx]['table_name']
        pair_count = table_pair_strength.get((s_table, t_table), 0)
        
        if pair_count >= self.min_table_links:
            rel_boost = min(
                self.table_pair_boost,
                0.02 * pair_count
            )
            boost += rel_boost
            reasons.append(f"table_pair_evidence_{pair_count}")
        
        boost = min(self.max_boost, boost)
        return boost, reasons