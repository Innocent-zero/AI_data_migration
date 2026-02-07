"""
Signal Weight Recalibration Module
Dynamically adjusts signal weights based on empirical performance
"""

import numpy as np
from typing import Dict, List, Tuple
from collections import defaultdict


class AdaptiveSignalWeighter:
    """
    Learns optimal signal weights from anchor matches
    Replaces uniform averaging with adaptive weighting
    """
    
    def __init__(self):
        self.learned_weights = None
        self.anchor_matches = []
    
    def calibrate_and_reweight(self, signal_details: List[List[Dict]],
                               source_cols: List[Dict],
                               target_cols: List[Dict]) -> Tuple[np.ndarray, Dict]:
        """
        Learn signal weights from anchor matches and recompute scores
        """
        # Identify anchor matches (high-confidence obvious pairs)
        anchors = self._identify_anchors(source_cols, target_cols)
        self.anchor_matches = anchors
        
        if not anchors:
            # Fallback to default weights
            return self._compute_uniform_scores(signal_details), {
                'calibration': 'failed_no_anchors',
                'weights': {}
            }
        
        # Learn weights
        weights = self._learn_weights(signal_details, anchors)
        self.learned_weights = weights
        
        # Recompute scores with learned weights
        weighted_matrix = self._compute_weighted_scores(signal_details, weights)
        
        return weighted_matrix, {
            'calibration': 'success',
            'weights': {k: float(v) for k, v in weights.items()},
            'anchor_count': len(anchors)
        }
    
    def _identify_anchors(self, source_cols: List[Dict],
                         target_cols: List[Dict]) -> List[Tuple[int, int]]:
        """
        Identify anchor matches - obviously correct pairs for calibration
        """
        anchors = []
        
        for src_idx, src in enumerate(source_cols):
            src_name = src['name'].lower().replace('_', '')
            
            best_match = None
            best_score = 0.0
            
            for tgt_idx, tgt in enumerate(target_cols):
                tgt_name = tgt['name'].lower().replace('_', '')
                
                # Compute comprehensive match score
                match_score = self._anchor_match_score(src, tgt, src_name, tgt_name)
                
                if match_score > best_score:
                    best_score = match_score
                    best_match = tgt_idx
            
            # Only include if very high confidence
            if best_score > 0.8:
                anchors.append((src_idx, best_match))
        
        return anchors
    
    def _anchor_match_score(self, src: Dict, tgt: Dict,
                           src_name: str, tgt_name: str) -> float:
        """
        Compute anchor match confidence score
        """
        score = 0.0
        
        # 1. Name similarity (most important)
        name_sim = self._compute_name_similarity(src_name, tgt_name)
        score += 0.6 * name_sim
        
        # 2. Data type compatibility
        src_type = src.get('data_type', '').upper()
        tgt_type = tgt.get('data_type', '').upper()
        
        if src_type == tgt_type:
            score += 0.2
        elif self._are_compatible_types(src_type, tgt_type):
            score += 0.1
        
        # 3. Cardinality similarity
        src_card = src.get('cardinality', 0)
        tgt_card = tgt.get('cardinality', 0)
        
        if src_card > 0 and tgt_card > 0:
            ratio = min(src_card, tgt_card) / max(src_card, tgt_card)
            score += 0.2 * ratio
        
        return score
    
    def _compute_name_similarity(self, name1: str, name2: str) -> float:
        """Enhanced name similarity"""
        # Exact match
        if name1 == name2:
            return 1.0
        
        # Semantic mapping
        semantic_map = {
            'customerid': 'clientid',
            'customername': 'clientname',
            'customerstatus': 'accountstatus',
            'customersince': 'registrationdate',
            'orderid': 'purchaseid',
            'orderdate': 'purchasedate',
            'productid': 'itemid',
            'productname': 'itemname',
            'productprice': 'itemprice',
            'zipcode': 'postalcode',
            'paymentmethod': 'paymenttype',
        }
        
        # Check semantic equivalence
        for src_sem, tgt_sem in semantic_map.items():
            if src_sem in name1 and tgt_sem in name2:
                return 0.95
            if tgt_sem in name1 and src_sem in name2:
                return 0.95
        
        # Substring containment
        if name1 in name2 or name2 in name1:
            return 0.7
        
        # Jaccard on character bigrams
        if len(name1) > 2 and len(name2) > 2:
            set1 = set(name1[i:i+2] for i in range(len(name1)-1))
            set2 = set(name2[i:i+2] for i in range(len(name2)-1))
            if set1 and set2:
                return len(set1 & set2) / len(set1 | set2)
        
        return 0.0
    
    def _are_compatible_types(self, type1: str, type2: str) -> bool:
        """Check type compatibility"""
        int_types = ['INT', 'INTEGER', 'BIGINT', 'SMALLINT']
        float_types = ['FLOAT', 'REAL', 'DOUBLE', 'DECIMAL', 'NUMERIC']
        text_types = ['VARCHAR', 'TEXT', 'CHAR', 'STRING']
        
        for group in [int_types, float_types, text_types]:
            if any(t in type1 for t in group) and any(t in type2 for t in group):
                return True
        
        return False
    
    def _learn_weights(self, signal_details: List[List[Dict]],
                      anchors: List[Tuple[int, int]]) -> Dict[str, float]:
        """
        Learn signal weights from anchor performance
        """
        # Collect signal scores for anchors
        signal_scores = defaultdict(list)
        
        for src_idx, tgt_idx in anchors:
            signals = signal_details[src_idx][tgt_idx]
            for sig_name, sig_result in signals.items():
                score = sig_result.get('score', 0)
                signal_scores[sig_name].append(score)
        
        # Compute weights based on anchor performance
        weights = {}
        total_performance = 0.0
        
        for sig_name, scores in signal_scores.items():
            # Weight = average score on anchors
            avg_score = np.mean(scores)
            weights[sig_name] = max(0.1, avg_score)  # Minimum weight 0.1
            total_performance += weights[sig_name]
        
        # Normalize weights
        if total_performance > 0:
            for sig_name in weights:
                weights[sig_name] /= total_performance
        
        return weights
    
    def _compute_weighted_scores(self, signal_details: List[List[Dict]],
                                 weights: Dict[str, float]) -> np.ndarray:
        """
        Compute scores using learned weights
        """
        n_source = len(signal_details)
        n_target = len(signal_details[0]) if n_source > 0 else 0
        
        weighted_matrix = np.zeros((n_source, n_target))
        
        for i in range(n_source):
            for j in range(n_target):
                signals = signal_details[i][j]
                
                weighted_sum = 0.0
                weight_total = 0.0
                
                for sig_name, sig_result in signals.items():
                    score = sig_result.get('score', 0)
                    weight = weights.get(sig_name, 1.0 / len(signals))
                    
                    weighted_sum += score * weight
                    weight_total += weight
                
                if weight_total > 0:
                    weighted_matrix[i, j] = weighted_sum / weight_total
        
        return weighted_matrix
    
    def _compute_uniform_scores(self, signal_details: List[List[Dict]]) -> np.ndarray:
        """Fallback to uniform weighting"""
        n_source = len(signal_details)
        n_target = len(signal_details[0]) if n_source > 0 else 0
        
        matrix = np.zeros((n_source, n_target))
        
        for i in range(n_source):
            for j in range(n_target):
                signals = signal_details[i][j]
                scores = [s.get('score', 0) for s in signals.values()]
                matrix[i, j] = np.mean(scores) if scores else 0.0
        
        return matrix