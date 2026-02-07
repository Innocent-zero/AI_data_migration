"""
Table-Level Statistical Prior Injection
Infers latent table roles from pure statistics
NO semantic labels, NO domain assumptions
"""

import numpy as np
from typing import Dict, List,Tuple 
from collections import defaultdict


class TablePriorInjector:
    """
    Inject weak statistical priors based on table topology
    Fully schema-agnostic, purely data-driven
    """
    
    def __init__(self, prior_strength=0.08):
        self.prior_strength = prior_strength
    
    def inject_priors(self, posterior_matrix: np.ndarray,
                     source_cols: List[Dict],
                     target_cols: List[Dict]) -> Tuple[np.ndarray, Dict]:
        """
        Inject table-level statistical priors
        
        Returns:
            prior_adjusted_matrix: np.ndarray
            prior_log: Dict with prior applications
        """
        adjusted = posterior_matrix.copy()
        prior_log = {}
        
        # Infer table roles (statistical only)
        source_table_stats = self._compute_table_statistics(source_cols)
        target_table_stats = self._compute_table_statistics(target_cols)
        
        # Compute table alignment scores
        table_alignments = self._compute_table_alignments(
            source_table_stats, target_table_stats
        )
        
        n_source, n_target = posterior_matrix.shape
        
        for src_idx in range(n_source):
            source_table = source_cols[src_idx].get('table_name', '')
            
            for tgt_idx in range(n_target):
                target_table = target_cols[tgt_idx].get('table_name', '')
                
                # Get alignment score for this table pair
                alignment_score = table_alignments.get(
                    (source_table, target_table), 0.0
                )
                
                if alignment_score > 0.5:
                    # Apply weak prior boost
                    prior_boost = self.prior_strength * alignment_score
                    new_score = min(0.99, adjusted[src_idx, tgt_idx] + prior_boost)
                    
                    if new_score > adjusted[src_idx, tgt_idx]:
                        adjusted[src_idx, tgt_idx] = new_score
                        
                        prior_log[(src_idx, tgt_idx)] = {
                            'prior_boost': float(prior_boost),
                            'alignment_score': float(alignment_score),
                            'source_table': source_table,
                            'target_table': target_table
                        }
        
        return adjusted, prior_log
    
    def _compute_table_statistics(self, columns: List[Dict]) -> Dict[str, Dict]:
        """Compute pure statistical features for each table"""
        
        table_stats = defaultdict(lambda: {
            'columns': [],
            'avg_cardinality': 0.0,
            'avg_null_pct': 0.0,
            'pk_count': 0,
            'fk_count': 0,
            'high_card_count': 0,
            'low_card_count': 0
        })
        
        # Group columns by table
        for col in columns:
            table_name = col.get('table_name', '')
            table_stats[table_name]['columns'].append(col)
        
        # Compute statistics
        for table_name, stats in table_stats.items():
            cols = stats['columns']
            n_cols = len(cols)
            
            if n_cols == 0:
                continue
            
            stats['avg_cardinality'] = np.mean([
                c.get('cardinality', 0) for c in cols
            ])
            stats['avg_null_pct'] = np.mean([
                c.get('null_percentage', 0) for c in cols
            ])
            stats['pk_count'] = sum(1 for c in cols if c.get('primary_key'))
            stats['fk_count'] = sum(1 for c in cols if c.get('foreign_key'))
            stats['high_card_count'] = sum(1 for c in cols if c.get('cardinality', 0) > 80)
            stats['low_card_count'] = sum(1 for c in cols if c.get('cardinality', 0) < 20)
            stats['column_count'] = n_cols
        
        return dict(table_stats)
    
    def _compute_table_alignments(self, source_stats: Dict[str, Dict],
                                  target_stats: Dict[str, Dict]) -> Dict[Tuple[str, str], float]:
        """
        Compute statistical alignment between table pairs
        NO semantic assumptions
        """
        alignments = {}
        
        for source_table, s_stats in source_stats.items():
            for target_table, t_stats in target_stats.items():
                score = 0.0
                
                # 1. Column count similarity
                s_cols = s_stats.get('column_count', 0)
                t_cols = t_stats.get('column_count', 0)
                
                if s_cols > 0 and t_cols > 0:
                    col_ratio = min(s_cols, t_cols) / max(s_cols, t_cols)
                    score += 0.2 * col_ratio
                
                # 2. Cardinality distribution similarity
                s_avg_card = s_stats.get('avg_cardinality', 0)
                t_avg_card = t_stats.get('avg_cardinality', 0)
                
                if s_avg_card > 0 and t_avg_card > 0:
                    card_ratio = min(s_avg_card, t_avg_card) / max(s_avg_card, t_avg_card)
                    score += 0.3 * card_ratio
                
                # 3. Null pattern similarity
                s_null = s_stats.get('avg_null_pct', 0)
                t_null = t_stats.get('avg_null_pct', 0)
                
                null_diff = abs(s_null - t_null)
                if null_diff < 20:
                    score += 0.2 * (1.0 - null_diff / 20.0)
                
                # 4. Key structure similarity
                s_pk = s_stats.get('pk_count', 0)
                t_pk = t_stats.get('pk_count', 0)
                s_fk = s_stats.get('fk_count', 0)
                t_fk = t_stats.get('fk_count', 0)
                
                if s_pk > 0 and t_pk > 0:
                    score += 0.15
                if s_fk > 0 and t_fk > 0:
                    score += 0.15
                
                alignments[(source_table, target_table)] = min(1.0, score)
        
        return alignments