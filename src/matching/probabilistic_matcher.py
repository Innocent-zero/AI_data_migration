"""
Probabilistic Matcher
Enhanced Fellegi-Sunter with negative evidence penalty
Updated to work with structural_consistency (NO entity_coherence)
"""

import numpy as np
from typing import Dict, List


class ProbabilisticMatcher:
    """Fellegi-Sunter probabilistic record linkage with negative evidence"""
    
    def __init__(self):
        # Prior probabilities
        self.p_match_prior = 0.5
        
        # Signal reliability (m-probabilities: P(feature | match))
        self.m_probs = {
            'name_embedding': 0.90,
            'datatype_compatibility': 0.95,
            'value_distribution': 0.85,
            'mutual_information': 0.80,
            'key_pattern': 0.90,
            'structural_consistency': 0.88  # Statistical structural alignment
        }
        
        # u-probabilities: P(feature | non-match)
        self.u_probs = {
            'name_embedding': 0.10,
            'datatype_compatibility': 0.20,
            'value_distribution': 0.15,
            'mutual_information': 0.15,
            'key_pattern': 0.15,
            'structural_consistency': 0.12  # Statistical structural mismatch
        }
    
    def compute_posterior(self, signal_scores: Dict[str, Dict]) -> Dict:
        """
        Compute posterior probability with negative evidence penalty
        
        Args:
            signal_scores: Dict mapping signal_name -> {score, confidence, explainable_features, ...}
        
        Returns:
            {
                "posterior_probability": float,
                "log_likelihood_ratio": float,
                "confidence": float,
                "negative_evidence_count": int
            }
        """
        log_likelihood_ratio = 0.0
        total_confidence = 0.0
        high_signal_count = 0
        negative_evidence_count = 0
        
        for signal_name, result in signal_scores.items():
            score = result['score']
            confidence = result['confidence']
            
            if signal_name not in self.m_probs:
                continue
            
            m_prob = self.m_probs[signal_name]
            u_prob = self.u_probs[signal_name]
            
            # Adjust m and u based on observed score
            score_weight = score ** 0.5
            adjusted_m = m_prob * score_weight + (1 - m_prob) * (1 - score_weight)
            adjusted_u = u_prob * (1 - score_weight) + (1 - u_prob) * score_weight
            
            # Avoid log(0)
            adjusted_m = max(0.01, min(0.99, adjusted_m))
            adjusted_u = max(0.01, min(0.99, adjusted_u))
            
            # Weight by confidence
            weight = confidence
            log_lr = weight * np.log(adjusted_m / adjusted_u)
            log_likelihood_ratio += log_lr
            total_confidence += confidence
            
            # Count high-scoring signals
            if score > 0.7:
                high_signal_count += 1
            
            # NEGATIVE EVIDENCE DETECTION
            negative_evidence_count += self._detect_negative_evidence(
                signal_name, score, result.get('explainable_features', {})
            )
        
        # Normalize confidence
        avg_confidence = total_confidence / len(signal_scores) if signal_scores else 0.5
        
        # Convert to posterior using Bayes
        prior_odds = self.p_match_prior / (1 - self.p_match_prior)
        posterior_odds = prior_odds * np.exp(log_likelihood_ratio)
        posterior_prob = posterior_odds / (1 + posterior_odds)
        
        # Boost confidence if multiple signals strongly agree
        if high_signal_count >= 3:
            boost = min(0.2, high_signal_count * 0.05)
            posterior_prob = min(0.99, posterior_prob + boost)
        
        # APPLY NEGATIVE EVIDENCE PENALTY (soft, not veto)
        if negative_evidence_count > 0:
            penalty_lambda = 0.6  # Reduced from 0.8 - less aggressive
            penalty_factor = np.exp(-penalty_lambda * negative_evidence_count)
            posterior_prob = posterior_prob * penalty_factor
        
        # Clip to valid range
        posterior_prob = float(np.clip(posterior_prob, 0.0, 1.0))
        
        return {
            "posterior_probability": posterior_prob,
            "log_likelihood_ratio": float(log_likelihood_ratio),
            "confidence": float(avg_confidence),
            "negative_evidence_count": negative_evidence_count
        }
    
    def _detect_negative_evidence(self, signal_name: str, score: float, 
                                  features: Dict) -> int:
        """
        Detect negative evidence from signal results
        Returns count of negative signals detected
        """
        count = 0
        
        # Datatype compatibility negative signals
        if signal_name == 'datatype_compatibility':
            if score < 0.3:
                source_type = features.get('source_type', '')
                target_type = features.get('target_type', '')
                
                # Strong incompatibilities
                if (source_type == 'integer' and target_type == 'text'):
                    count += 1
                if (source_type == 'temporal' and target_type in ['integer', 'float']):
                    count += 1
        
        # Key pattern negative signals
        if signal_name == 'key_pattern':
            features_dict = features
            if features_dict.get('source_is_pk') and not features_dict.get('target_is_pk'):
                match_type = features_dict.get('match_type', '')
                if 'different_categories' in match_type:
                    count += 1
        
        # Structural consistency negative signals (pure statistics)
        if signal_name == 'structural_consistency':
            if score < 0.3:
                # Only penalize if there's actual mismatch, not just lack of evidence
                if not features.get('structural_role_match', False):
                    degree_diff = abs(features.get('source_degree', 0) - features.get('target_degree', 0))
                    if degree_diff > 2:
                        count += 1
        
        return count
    
    def batch_compute(self, all_signal_scores: List[Dict[str, Dict]]) -> List[Dict]:
        """Compute posterior for multiple pairs"""
        results = []
        for signal_scores in all_signal_scores:
            results.append(self.compute_posterior(signal_scores))
        return results