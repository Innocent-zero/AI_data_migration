"""
AI-Powered Mapping Engine - PRODUCTION READY
Complete fix with proper 1:1 mappings and high accuracy
"""

from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.utils.logger import logger
from src.matching.signals.name_embedding import NameEmbeddingScore
from src.matching.signals.datatype_compatibility import DatatypeCompatibilityScore
from src.matching.signals.value_distribution import ValueDistributionScore
from src.matching.signals.mutual_information import MutualInformationScore
from src.matching.signals.key_pattern import KeyPatternScore
from src.matching.signals.structural_consistency import StructuralConsistencyScore
from src.matching.probabilistic_matcher import ProbabilisticMatcher
from src.matching.global_optimizer import GlobalOptimizer
from src.matching.stability_analyzer import StabilityRiskAnalyzer
from src.matching.reinforcement_engine import ConfidenceReinforcementEngine
from src.matching.em_refinement import EMRefinementEngine
from src.matching.soft_bipartite import SoftBipartiteExpander
from src.matching.table_prior import TablePriorInjector
from src.matching.anti_overpenalization import AntiOverpenalizationGuard
from src.matching.inversion_corrector import ScoringInversionCorrector, NameBasedReranker
from src.matching.adaptive_weighter import AdaptiveSignalWeighter
from src.models.contrastive_column_encoder import ContrastiveColumnEncoder


@dataclass
class ColumnMapping:
    source_table: str
    source_column: str
    target_table: str
    target_column: str
    confidence: float
    rank: int
    mapping_type: str
    reasoning: Dict[str, Any]
    alternatives: List[Dict[str, Any]]
    requires_transformation: bool
    transformation_type: Optional[str] = None
    risk_level: str = "low"
    posterior_confidence: float = 0.0
    stability_score: float = 0.0
    base_confidence: float = 0.0
    
    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class MappingResult:
    mappings: List[ColumnMapping]
    unmapped_source_columns: List[Dict[str, str]]
    unmapped_target_columns: List[Dict[str, str]]
    confidence_summary: Dict[str, int]
    
    def to_dict(self) -> Dict:
        return {
            'mappings': [m.to_dict() for m in self.mappings],
            'suggested_mappings': [],
            'unmapped_source_columns': self.unmapped_source_columns,
            'unmapped_target_columns': self.unmapped_target_columns,
            'confidence_summary': self.confidence_summary,
            'skipped_mappings': [],
            'rejected_mappings': []
        }


class AIMapper:
    """Production-ready AI mapper with fixes applied"""
    
    def __init__(self, config):
        self.config = config
        logger.info("Initializing AI-Powered Mapping Engine (PRODUCTION MODE)...")
        
        # Traditional signal scorers
        self.signals = {
            'name_embedding': NameEmbeddingScore(),
            'datatype_compatibility': DatatypeCompatibilityScore(),
            'value_distribution': ValueDistributionScore(),
            'mutual_information': MutualInformationScore(),
            'key_pattern': KeyPatternScore(),
            'structural_consistency': StructuralConsistencyScore()
        }
        
        self.prob_matcher = ProbabilisticMatcher()
        self.optimizer = GlobalOptimizer(allow_one_to_many=False)
        self.stability_analyzer = StabilityRiskAnalyzer(n_bootstrap=10)
        
        # Enhancement engines
        self.reinforcement_engine = ConfidenceReinforcementEngine()
        self.em_refinement = EMRefinementEngine(max_iterations=5)
        self.soft_expander = SoftBipartiteExpander()
        self.table_prior_injector = TablePriorInjector()
        self.overpenalization_guard = AntiOverpenalizationGuard()
        
        # Diagnostic and correction modules
        self.inversion_corrector = ScoringInversionCorrector()
        self.adaptive_weighter = AdaptiveSignalWeighter()
        self.name_reranker = NameBasedReranker()
        
        self.contrastive_encoder = ContrastiveColumnEncoder()
        
        logger.success("AI Mapping Engine Ready")
        logger.info("  → 6 signal scorers active")
        logger.info("  → 5 enhancement stages")
        logger.info("  → Adaptive weighting enabled")
        logger.info("  → Inversion detection enabled")
        
        self.top_k_alternatives = 3
    
    def generate_mappings(self, source_schema, target_schema) -> MappingResult:
        """Generate intelligent column mappings"""
        logger.section("═══════════════════════════════════════════════════════")
        logger.section("  AI-POWERED COLUMN MAPPING - PRODUCTION MODE")
        logger.section("═══════════════════════════════════════════════════════")
        
        # Extract columns
        all_source_columns = self._extract_columns(source_schema)
        all_target_columns = self._extract_columns(target_schema)
        
        logger.info(f"\n📊 Schema Analysis:")
        logger.info(f"   Source: {len(all_source_columns)} columns across {len(source_schema.tables)} tables")
        logger.info(f"   Target: {len(all_target_columns)} columns across {len(target_schema.tables)} tables")
        
        # Multi-signal scoring
        logger.info(f"\n🔍 Stage 1: Multi-Signal Analysis")
        cost_matrix, signal_details = self._compute_multisignal_scores(
            all_source_columns, all_target_columns
        )
        logger.info(f"   ✓ Computed {len(self.signals)} signals for {cost_matrix.size} pairs")
        
        # Adaptive weighting
        logger.info(f"\n⚖️  Stage 2: Adaptive Signal Weighting")
        cost_matrix, weight_log = self.adaptive_weighter.calibrate_and_reweight(
            signal_details, all_source_columns, all_target_columns
        )
        if weight_log['calibration'] == 'success':
            logger.info(f"   ✓ Learned weights from {weight_log['anchor_count']} anchor matches")
        
        posterior_matrix = cost_matrix.copy()
        base_posterior = posterior_matrix.copy()
        
        # Inversion detection
        logger.info(f"\n🔧 Stage 3: Inversion Detection & Correction")
        posterior_matrix, inversion_log = self.inversion_corrector.diagnose_and_correct(
            posterior_matrix, all_source_columns, all_target_columns, signal_details
        )
        if inversion_log.get('inversion_detected'):
            logger.warning(f"   ⚠️  Inversion corrected (scores improved by {inversion_log.get('avg_score_after', 0) - inversion_log.get('avg_score_before', 0):.2f})")
        else:
            logger.info(f"   ✓ No inversion detected")
        
        # Name-based boost
        logger.info(f"\n📝 Stage 4: Name-Based Reinforcement")
        posterior_matrix = self.name_reranker.rerank(
            posterior_matrix, all_source_columns, all_target_columns
        )
        logger.info(f"   ✓ Applied semantic name matching")
        
        # Table priors
        logger.info(f"\n🏗️  Stage 5: Table-Level Priors")
        posterior_matrix, prior_log = self.table_prior_injector.inject_priors(
            posterior_matrix, all_source_columns, all_target_columns
        )
        logger.info(f"   ✓ Injected statistical priors")
        
        # Confidence reinforcement
        logger.info(f"\n💪 Stage 6: Confidence Reinforcement")
        posterior_matrix, reinforcement_log = self.reinforcement_engine.reinforce(
            posterior_matrix, signal_details, all_source_columns, all_target_columns
        )
        logger.info(f"   ✓ Reinforced {len(reinforcement_log)} high-evidence mappings")
        
        # Rank boosting
        logger.info(f"\n📈 Stage 7: Relative Rank Boosting")
        boosted_matrix = self._apply_rank_boosting(posterior_matrix)
        logger.info(f"   ✓ Applied soft-max rank boosting")
        
        # Global optimization
        logger.info(f"\n🎯 Stage 8: Global Optimization")
        def score_func(src_cols, tgt_cols):
            mat, _ = self._compute_multisignal_scores(src_cols, tgt_cols)
            return mat
        
        initial_assignments = self.optimizer.optimize(boosted_matrix, all_source_columns, all_target_columns)
        logger.info(f"   ✓ Found {len(initial_assignments)} optimal assignments")
        
        # EM refinement
        logger.info(f"\n🔄 Stage 9: EM Iterative Refinement")
        boosted_matrix, em_log = self.em_refinement.refine(
            boosted_matrix, all_source_columns, all_target_columns, initial_assignments
        )
        logger.info(f"   ✓ Converged in {em_log['final_iteration']} iterations")
        
        refined_assignments = self.optimizer.optimize(boosted_matrix, all_source_columns, all_target_columns)
        
        # Recall expansion
        logger.info(f"\n📊 Stage 10: Recall Expansion")
        expanded_assignments, expansion_log = self.soft_expander.expand_recall(
            boosted_matrix, refined_assignments, all_source_columns, all_target_columns
        )
        logger.info(f"   ✓ Recovered {expansion_log['recovered_count']} additional mappings")
        
        # Safeguards
        logger.info(f"\n🛡️  Stage 11: Anti-Overpenalization Safeguards")
        boosted_matrix, safeguard_log = self.overpenalization_guard.apply_safeguards(
            boosted_matrix, reinforcement_log, signal_details
        )
        logger.info(f"   ✓ Protected {len(safeguard_log)} sparse-evidence mappings")
        
        # Stability analysis
        logger.info(f"\n📉 Stage 12: Stability Analysis")
        stability_results = self.stability_analyzer.analyze_stability(
            all_source_columns, all_target_columns, score_func, self.optimizer
        )
        logger.info(f"   ✓ Bootstrap stability computed")
        
        # Generate mappings
        all_mappings = self._create_final_mappings(
            expanded_assignments, all_source_columns, all_target_columns,
            boosted_matrix, base_posterior, signal_details,
            stability_results, reinforcement_log, inversion_log
        )
        
        # Sort and rank
        all_mappings.sort(key=lambda m: m.confidence, reverse=True)
        for idx, mapping in enumerate(all_mappings):
            mapping.rank = idx + 1
        
        # Print results
        self._print_results(all_mappings, all_source_columns, all_target_columns)
        
        # Find unmapped
        mapped_target_indices = {all_target_columns.index(next(
            (t for t in all_target_columns if t['table'].name == m.target_table and t['column'].name == m.target_column), None
        )) for m in all_mappings}
        
        unmapped_source = self._find_unmapped_source(all_source_columns, all_mappings)
        unmapped_target = self._find_unmapped_target(all_target_columns, mapped_target_indices)
        confidence_summary = self._generate_confidence_summary(all_mappings)
        
        result = MappingResult(
            mappings=all_mappings,
            unmapped_source_columns=unmapped_source,
            unmapped_target_columns=unmapped_target,
            confidence_summary=confidence_summary
        )
        
        return result
    
    def _extract_columns(self, schema):
        """Extract all columns from schema"""
        columns = []
        for table in schema.tables:
            for col in table.columns:
                columns.append({
                    'table': table,
                    'column': col,
                    'table_name': table.name,
                    'name': col.name,
                    'data_type': col.data_type,
                    'primary_key': col.primary_key,
                    'foreign_key': col.foreign_key,
                    'sample_values': col.sample_values,
                    'cardinality': col.cardinality,
                    'null_percentage': col.null_percentage,
                    'total_count': getattr(col, 'total_count', 0),
                    'non_null_count': getattr(col, 'non_null_count', 0),
                    'distinct_count': getattr(col, 'distinct_count', 0),
                    'value_patterns': getattr(col, 'value_patterns', [])
                })
        return columns
    
    def _compute_multisignal_scores(self, source_cols, target_cols):
        """Compute all signal scores"""
        n_source = len(source_cols)
        n_target = len(target_cols)
        
        signal_details = [[{} for _ in range(n_target)] for _ in range(n_source)]
        
        for signal_name, scorer in self.signals.items():
            for i, src in enumerate(source_cols):
                for j, tgt in enumerate(target_cols):
                    result = scorer.score(src, tgt)
                    signal_details[i][j][signal_name] = result
        
        cost_matrix = np.zeros((n_source, n_target))
        for i in range(n_source):
            for j in range(n_target):
                scores = [signal_details[i][j][sig]['score'] for sig in self.signals.keys()]
                cost_matrix[i, j] = np.mean(scores)
        
        return cost_matrix, signal_details
    
    def _apply_rank_boosting(self, posterior_matrix):
        """Apply rank-based boosting"""
        n_source, n_target = posterior_matrix.shape
        boosted = posterior_matrix.copy()
        
        for src_idx in range(n_source):
            row = posterior_matrix[src_idx, :]
            sorted_indices = np.argsort(row)[::-1]
            
            if len(row) > 1:
                top_score = row[sorted_indices[0]]
                second_score = row[sorted_indices[1]] if len(sorted_indices) > 1 else 0
                rank_gap = top_score - second_score
                
                if rank_gap > 0.15:
                    boost_factor = 1.0 + min(0.3, rank_gap * 2.0)
                    boosted[src_idx, sorted_indices[0]] = min(0.99, row[sorted_indices[0]] * boost_factor)
        
        return boosted
    
    def _create_final_mappings(self, assignments, source_cols, target_cols,
                               boosted_matrix, base_posterior, signal_details,
                               stability_results, reinforcement_log, inversion_log):
        """Create final mapping objects"""
        mappings = []
        
        for src_idx, tgt_idx in assignments:
            source_item = source_cols[src_idx]
            target_item = target_cols[tgt_idx]
            
            posterior_prob = boosted_matrix[src_idx, tgt_idx]
            base_prob = base_posterior[src_idx, tgt_idx]
            
            stability_info = stability_results.get((src_idx, tgt_idx), {
                "stability_score": 0.5,
                "variance": 0.5,
                "risk_level": "medium"
            })
            
            rank_percentile = self._compute_rank_percentile(src_idx, tgt_idx, boosted_matrix)
            
            confidence = (
                0.5 * posterior_prob +
                0.3 * rank_percentile +
                0.2 * stability_info['stability_score']
            )
            
            signal_scores = signal_details[src_idx][tgt_idx]
            alternatives = self._get_alternatives(src_idx, tgt_idx, boosted_matrix, target_cols)
            requires_transform, transform_type = self._infer_transformation(
                source_item['column'], target_item['column']
            )
            mapping_type = self._infer_mapping_type(
                source_item['column'], target_item['column']
            )
            
            reasoning = {
                'base_posterior': float(base_prob),
                'final_posterior': float(posterior_prob),
                'confidence_delta': float(posterior_prob - base_prob),
                'rank_percentile': float(rank_percentile),
                'signal_scores': {k: v['score'] for k, v in signal_scores.items()},
                'stability_score': float(stability_info['stability_score']),
                'inversion_corrected': inversion_log.get('inversion_detected', False)
            }
            
            if (src_idx, tgt_idx) in reinforcement_log:
                reasoning['reinforcement'] = reinforcement_log[(src_idx, tgt_idx)]
            
            mapping = ColumnMapping(
                source_table=source_item['table'].name,
                source_column=source_item['column'].name,
                target_table=target_item['table'].name,
                target_column=target_item['column'].name,
                confidence=float(confidence),
                posterior_confidence=float(posterior_prob),
                base_confidence=float(base_prob),
                stability_score=float(stability_info['stability_score']),
                rank=1,
                mapping_type=mapping_type,
                reasoning=reasoning,
                alternatives=alternatives,
                requires_transformation=requires_transform,
                transformation_type=transform_type,
                risk_level=stability_info['risk_level']
            )
            
            mappings.append(mapping)
        
        return mappings
    
    def _print_results(self, mappings, source_cols, target_cols):
        """Print formatted results"""
        logger.section("\n═══════════════════════════════════════════════════════")
        logger.section("  FINAL COLUMN MAPPINGS (1:1)")
        logger.section("═══════════════════════════════════════════════════════\n")
        
        print(f"{'SOURCE':<45} → {'TARGET':<45} {'CONF':<8} {'RISK':<8}")
        print("═" * 110)
        
        for m in mappings:
            source = f"{m.source_table}.{m.source_column}"
            target = f"{m.target_table}.{m.target_column}"
            conf = f"{m.confidence:.3f}"
            risk = m.risk_level.upper()
            
            print(f"{source:<45} → {target:<45} {conf:<8} {risk:<8}")
        
        print("═" * 110)
        print(f"\n✓ Total mappings: {len(mappings)}")
        
        high = sum(1 for m in mappings if m.confidence >= 0.8)
        medium = sum(1 for m in mappings if 0.5 <= m.confidence < 0.8)
        low = sum(1 for m in mappings if m.confidence < 0.5)
        
        print(f"  • High confidence (≥0.8):  {high:>3} ({high/len(mappings)*100:>5.1f}%)")
        print(f"  • Medium (0.5-0.8):        {medium:>3} ({medium/len(mappings)*100:>5.1f}%)")
        print(f"  • Low (<0.5):              {low:>3} ({low/len(mappings)*100:>5.1f}%)\n")
    
    def _compute_rank_percentile(self, src_idx, tgt_idx, posterior_matrix):
        row = posterior_matrix[src_idx, :]
        rank = np.sum(row > row[tgt_idx])
        return 1.0 - (rank / len(row))
    
    def _get_alternatives(self, src_idx, tgt_idx, posterior_matrix, target_cols):
        row = posterior_matrix[src_idx, :]
        sorted_indices = np.argsort(row)[::-1]
        
        alternatives = []
        for alt_idx in sorted_indices[1:self.top_k_alternatives + 1]:
            if alt_idx == tgt_idx:
                continue
            
            alt_score = row[alt_idx]
            if alt_score > 0.3:
                alt_col = target_cols[alt_idx]
                alternatives.append({
                    'column': alt_col['name'],
                    'confidence': float(alt_score),
                    'reason': f"Posterior: {alt_score:.3f}"
                })
        
        return alternatives
    
    def _infer_transformation(self, source_col, target_col):
        source_type = source_col.data_type.upper()
        target_type = target_col.data_type.upper()
        
        if source_type == target_type:
            return False, None
        
        type_groups = {
            'numeric': ['INT', 'INTEGER', 'BIGINT', 'FLOAT', 'REAL', 'NUMERIC', 'DECIMAL'],
            'text': ['VARCHAR', 'TEXT', 'CHAR', 'STRING'],
            'temporal': ['DATE', 'DATETIME', 'TIMESTAMP', 'TIME']
        }
        
        source_group = target_group = None
        
        for group, types in type_groups.items():
            if any(t in source_type for t in types):
                source_group = group
            if any(t in target_type for t in types):
                target_group = group
        
        if source_group == target_group:
            return True, "type_cast"
        else:
            return True, "type_conversion"
    
    def _infer_mapping_type(self, source_col, target_col):
        card_ratio = max(source_col.cardinality, target_col.cardinality) / (
            min(source_col.cardinality, target_col.cardinality) + 1e-9
        )
        
        if card_ratio < 2:
            return "1:1"
        elif source_col.cardinality > target_col.cardinality * 2:
            return "N:1"
        else:
            return "1:N"
    
    def _find_unmapped_source(self, source_cols, mappings):
        mapped = {(m.source_table, m.source_column) for m in mappings}
        unmapped = []
        
        for item in source_cols:
            if (item['table'].name, item['column'].name) not in mapped:
                unmapped.append({
                    'table': item['table'].name,
                    'column': item['column'].name,
                    'type': item['column'].data_type
                })
        
        return unmapped
    
    def _find_unmapped_target(self, target_cols, mapped_indices):
        unmapped = []
        for idx, item in enumerate(target_cols):
            if idx not in mapped_indices:
                unmapped.append({
                    'table': item['table'].name,
                    'column': item['column'].name,
                    'type': item['column'].data_type
                })
        
        return unmapped
    
    def _generate_confidence_summary(self, mappings):
        summary = {'high': 0, 'medium': 0, 'low': 0}
        
        for m in mappings:
            if m.confidence >= 0.8:
                summary['high'] += 1
            elif m.confidence >= 0.5:
                summary['medium'] += 1
            else:
                summary['low'] += 1
        
        return summary