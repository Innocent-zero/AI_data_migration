"""
Scoring Inversion Diagnostic and Correction Module
Identifies and fixes inverted confidence scores
"""

import numpy as np
from typing import Dict, List, Tuple
from collections import defaultdict


class ScoringInversionCorrector:
    """
    Diagnoses and corrects scoring inversions where:
    - Obviously correct mappings score low
    - Obviously incorrect mappings score high
    """
    
    def __init__(self):
        self.inversion_detected = False
        self.correction_log = {}
    
    def diagnose_and_correct(self, posterior_matrix: np.ndarray,
                            source_cols: List[Dict],
                            target_cols: List[Dict],
                            signal_details: List[List[Dict]]) -> Tuple[np.ndarray, Dict]:
        """
        Detect if scoring is inverted and correct if needed
        """
        # Sample high-confidence "obvious" matches
        obvious_matches = self._identify_obvious_matches(
            source_cols, target_cols
        )
        
        if not obvious_matches:
            return posterior_matrix, {'inversion_detected': False}
        
        # Check if obvious matches have LOW scores
        obvious_scores = []
        for src_idx, tgt_idx in obvious_matches:
            score = posterior_matrix[src_idx, tgt_idx]
            obvious_scores.append(score)
        
        avg_obvious_score = np.mean(obvious_scores)
        
        # INVERSION DETECTION: Obvious matches average < 0.5
        if avg_obvious_score < 0.5:
            self.inversion_detected = True
            print(f"\n⚠️  SCORING INVERSION DETECTED!")
            print(f"    Obvious matches averaging: {avg_obvious_score:.3f}")
            print(f"    Expected: >0.8")
            print(f"    Applying correction...")
            
            # Apply correction
            corrected = self._apply_correction(
                posterior_matrix, source_cols, target_cols,
                signal_details, obvious_matches
            )
            
            return corrected, {
                'inversion_detected': True,
                'correction_applied': True,
                'obvious_matches_found': len(obvious_matches),
                'avg_score_before': float(avg_obvious_score),
                'avg_score_after': float(np.mean([corrected[s, t] for s, t in obvious_matches]))
            }
        
        return posterior_matrix, {'inversion_detected': False}
    
    def _identify_obvious_matches(self, source_cols: List[Dict],
                                  target_cols: List[Dict]) -> List[Tuple[int, int]]:
        """
        Identify obviously correct mappings based on name similarity
        """
        obvious = []
        
        for src_idx, src in enumerate(source_cols):
            src_name = src['name'].lower().replace('_', '').replace(' ', '')
            src_table = src.get('table_name', '').lower()
            
            for tgt_idx, tgt in enumerate(target_cols):
                tgt_name = tgt['name'].lower().replace('_', '').replace(' ', '')
                tgt_table = tgt.get('table_name', '').lower()
                
                # Very strong name matches
                if self._is_obvious_match(src_name, tgt_name, src_table, tgt_table):
                    obvious.append((src_idx, tgt_idx))
        
        return obvious
    
    def _is_obvious_match(self, src_name: str, tgt_name: str,
                         src_table: str, tgt_table: str) -> bool:
        """Check if this is an obvious match"""
        
        # Exact match
        if src_name == tgt_name:
            return True
        
        # ID column matches
        id_patterns = [
            ('customerid', 'clientid'),
            ('productid', 'productid'),
            ('orderid', 'purchaseid'),
            ('userid', 'userid'),
        ]
        
        for src_pat, tgt_pat in id_patterns:
            if src_pat in src_name and tgt_pat in tgt_name:
                return True
        
        # Semantic equivalents
        equivalents = [
            ('customername', 'clientname'),
            ('customername', 'clientfullname'),
            ('productname', 'itemname'),
            ('orderdate', 'purchasedate'),
            ('price', 'price'),
            ('quantity', 'quantity'),
            ('zipcode', 'postalcode'),
            ('status', 'status'),
        ]
        
        for src_eq, tgt_eq in equivalents:
            if src_eq in src_name and tgt_eq in tgt_name:
                return True
        
        # High overlap
        if len(src_name) > 4 and len(tgt_name) > 4:
            # Jaccard similarity
            set1 = set(src_name[i:i+2] for i in range(len(src_name)-1))
            set2 = set(tgt_name[i:i+2] for i in range(len(tgt_name)-1))
            if set1 and set2:
                jaccard = len(set1 & set2) / len(set1 | set2)
                if jaccard > 0.7:
                    return True
        
        return False
    
    def _apply_correction(self, posterior_matrix: np.ndarray,
                         source_cols: List[Dict],
                         target_cols: List[Dict],
                         signal_details: List[List[Dict]],
                         obvious_matches: List[Tuple[int, int]]) -> np.ndarray:
        """
        Apply scoring correction
        
        Strategy: Re-weight signals based on obvious match performance
        """
        n_source, n_target = posterior_matrix.shape
        corrected = np.zeros((n_source, n_target))
        
        # Analyze which signals are reliable vs inverted
        signal_reliability = self._analyze_signal_reliability(
            signal_details, obvious_matches
        )
        
        print(f"\n    Signal Reliability Analysis:")
        for sig, rel in signal_reliability.items():
            print(f"      {sig}: {rel:.3f}")
        
        # Recompute scores with corrected weights
        for src_idx in range(n_source):
            for tgt_idx in range(n_target):
                signals = signal_details[src_idx][tgt_idx]
                
                weighted_sum = 0.0
                weight_total = 0.0
                
                for sig_name, sig_result in signals.items():
                    score = sig_result.get('score', 0)
                    reliability = signal_reliability.get(sig_name, 0.5)
                    
                    # If signal is inverted (reliability < 0.3), flip it
                    if reliability < 0.3:
                        score = 1.0 - score  # INVERT
                    
                    weighted_sum += score * reliability
                    weight_total += reliability
                
                if weight_total > 0:
                    corrected[src_idx, tgt_idx] = weighted_sum / weight_total
                else:
                    corrected[src_idx, tgt_idx] = 0.5
        
        return corrected
    
    def _analyze_signal_reliability(self, signal_details: List[List[Dict]],
                                    obvious_matches: List[Tuple[int, int]]) -> Dict[str, float]:
        """
        Determine which signals are reliable by checking obvious match scores
        """
        signal_scores = defaultdict(list)
        
        # Collect scores for obvious matches
        for src_idx, tgt_idx in obvious_matches:
            signals = signal_details[src_idx][tgt_idx]
            for sig_name, sig_result in signals.items():
                score = sig_result.get('score', 0)
                signal_scores[sig_name].append(score)
        
        # Compute reliability: avg score on obvious matches
        reliability = {}
        for sig_name, scores in signal_scores.items():
            avg = np.mean(scores)
            reliability[sig_name] = avg
        
        return reliability


class NameBasedReranker:
    """
    Emergency fallback: Use name similarity as primary signal
    when other signals are failing
    """
    
    def rerank(self, posterior_matrix: np.ndarray,
              source_cols: List[Dict],
              target_cols: List[Dict]) -> np.ndarray:
        """
        Apply name-based re-ranking boost
        """
        n_source, n_target = posterior_matrix.shape
        reranked = posterior_matrix.copy()
        
        for src_idx in range(n_source):
            src_name = source_cols[src_idx]['name'].lower()
            
            for tgt_idx in range(n_target):
                tgt_name = target_cols[tgt_idx]['name'].lower()
                
                # Compute name similarity
                name_sim = self._name_similarity(src_name, tgt_name)
                
                # Boost based on name similarity
                if name_sim > 0.7:
                    boost = 0.3 * name_sim
                    reranked[src_idx, tgt_idx] = min(0.99, 
                        posterior_matrix[src_idx, tgt_idx] + boost)
        
        return reranked
    
    def _name_similarity(self, name1: str, name2: str) -> float:
        """Compute name similarity"""
        # Remove common variations
        n1 = name1.replace('_', '').replace(' ', '').replace('-', '')
        n2 = name2.replace('_', '').replace(' ', '').replace('-', '')
        
        # Exact match
        if n1 == n2:
            return 1.0
        
        # Semantic equivalents
        equivalents = {
            'customer': ['client', 'customer'],
            'order': ['purchase', 'order'],
            'product': ['item', 'product', 'inventory'],
            'name': ['name', 'fullname'],
            'date': ['date', 'datetime', 'time'],
            'id': ['id', 'identifier', 'key'],
        }
        
        # Check equivalents
        for base, variants in equivalents.items():
            if any(v in n1 for v in variants) and any(v in n2 for v in variants):
                # Same semantic group
                # Check suffix/prefix match
                for v1 in variants:
                    for v2 in variants:
                        if v1 in n1 and v2 in n2:
                            # Remove these and check remainder
                            r1 = n1.replace(v1, '')
                            r2 = n2.replace(v2, '')
                            if r1 == r2 and len(r1) > 0:
                                return 0.9
        
        # Jaccard similarity
        if len(n1) > 2 and len(n2) > 2:
            set1 = set(n1[i:i+2] for i in range(len(n1)-1))
            set2 = set(n2[i:i+2] for i in range(len(n2)-1))
            if set1 and set2:
                return len(set1 & set2) / len(set1 | set2)
        
        return 0.0