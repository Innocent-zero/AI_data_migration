"""
Anti-Overpenalization Safeguards
Distinguishes lack of evidence from conflicting evidence
Prevents correct sparse mappings from being punished below random
"""

import numpy as np
from typing import Dict, List,Tuple


class AntiOverpenalizationGuard:
    """
    Safeguards against over-penalization of valid mappings
    Confidence floors for reinforced mappings
    """
    
    def __init__(self, min_confidence_floor=0.25, reinforced_floor=0.45):
        self.min_confidence_floor = min_confidence_floor
        self.reinforced_floor = reinforced_floor
    
    def apply_safeguards(self, posterior_matrix: np.ndarray,
                        reinforcement_log: Dict,
                        signal_details: List[List[Dict]]) -> Tuple[np.ndarray, Dict]:
        """
        Apply confidence floors and distinguish evidence types
        
        Returns:
            safeguarded_matrix: np.ndarray
            safeguard_log: Dict
        """
        safeguarded = posterior_matrix.copy()
        safeguard_log = {}
        
        n_source, n_target = posterior_matrix.shape
        
        for src_idx in range(n_source):
            for tgt_idx in range(n_target):
                current_conf = posterior_matrix[src_idx, tgt_idx]
                
                # Check if this mapping was reinforced
                was_reinforced = (src_idx, tgt_idx) in reinforcement_log
                
                # Analyze evidence type
                evidence_analysis = self._analyze_evidence(
                    signal_details[src_idx][tgt_idx]
                )
                
                # Determine appropriate floor
                if was_reinforced:
                    floor = self.reinforced_floor
                    reason = "reinforced_mapping"
                elif evidence_analysis['has_positive_evidence'] and not evidence_analysis['has_conflicting_evidence']:
                    floor = self.min_confidence_floor
                    reason = "positive_sparse_evidence"
                elif evidence_analysis['uncertainty_state']:
                    floor = self.min_confidence_floor
                    reason = "uncertainty_not_conflict"
                else:
                    floor = 0.0  # No floor for truly conflicting evidence
                    reason = "conflicting_evidence"
                
                # Apply floor
                if current_conf < floor and evidence_analysis['has_positive_evidence']:
                    safeguarded[src_idx, tgt_idx] = floor
                    safeguard_log[(src_idx, tgt_idx)] = {
                        'original_confidence': float(current_conf),
                        'floor_applied': float(floor),
                        'reason': reason,
                        'evidence_type': evidence_analysis['evidence_type']
                    }
        
        return safeguarded, safeguard_log
    
    def _analyze_evidence(self, signal_scores: Dict[str, Dict]) -> Dict:
        """
        Analyze evidence type: positive, negative, uncertain, conflicting
        """
        positive_count = 0
        negative_count = 0
        uncertain_count = 0
        
        for signal_name, result in signal_scores.items():
            score = result.get('score', 0)
            confidence = result.get('confidence', 0)
            
            # High confidence + high score = positive evidence
            if confidence > 0.6 and score > 0.6:
                positive_count += 1
            # High confidence + low score = negative (conflicting) evidence
            elif confidence > 0.6 and score < 0.4:
                negative_count += 1
            # Low confidence = uncertain (lack of evidence, not conflict)
            elif confidence < 0.5:
                uncertain_count += 1
        
        has_positive = positive_count >= 2
        has_conflicting = negative_count >= 2
        is_uncertain = uncertain_count >= 3
        
        # Determine evidence type
        if has_conflicting:
            evidence_type = "conflicting"
        elif has_positive and not has_conflicting:
            evidence_type = "positive_sparse"
        elif is_uncertain:
            evidence_type = "uncertain"
        else:
            evidence_type = "mixed"
        
        return {
            'has_positive_evidence': has_positive,
            'has_conflicting_evidence': has_conflicting,
            'uncertainty_state': is_uncertain,
            'evidence_type': evidence_type,
            'positive_count': positive_count,
            'negative_count': negative_count,
            'uncertain_count': uncertain_count
        }