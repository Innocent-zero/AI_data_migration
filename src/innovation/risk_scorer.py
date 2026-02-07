"""
Risk Scorer Module (INNOVATION #1)
Quantifies migration risk for each mapping with detailed scoring
"""

from typing import Dict, List
from dataclasses import dataclass

from ..utils.logger import logger


@dataclass
class RiskAssessment:
    """Detailed risk assessment for a mapping"""
    mapping_id: str
    overall_risk_score: float  # 0-100
    risk_level: str  # low, medium, high, critical
    risk_factors: Dict[str, float]
    mitigation_strategies: List[str]
    confidence_impact: float
    
    def to_dict(self) -> Dict:
        return {
            'mapping_id': self.mapping_id,
            'overall_risk_score': self.overall_risk_score,
            'risk_level': self.risk_level,
            'risk_factors': self.risk_factors,
            'mitigation_strategies': self.mitigation_strategies,
            'confidence_impact': self.confidence_impact
        }


class RiskScorer:
    """INNOVATION: Advanced risk scoring system"""
    
    def __init__(self):
        self.risk_weights = {
            'confidence': 0.30,
            'data_type_mismatch': 0.20,
            'key_column': 0.25,
            'null_handling': 0.10,
            'transformation_complexity': 0.15
        }
    
    def assess_risk(self, mapping: Dict, source_col_profile: Dict, 
                   target_col_profile: Dict) -> RiskAssessment:
        """Perform comprehensive risk assessment"""
        
        risk_factors = {}
        mitigation_strategies = []
        
        # Factor 1: Confidence-based risk
        confidence = mapping['confidence']
        conf_risk = (1 - confidence) * 100
        risk_factors['confidence_risk'] = conf_risk
        
        if conf_risk > 50:
            mitigation_strategies.append("Manual review required before migration")
        elif conf_risk > 30:
            mitigation_strategies.append("Consider A/B testing with sample data")
        
        # Factor 2: Data type mismatch risk
        source_type = source_col_profile.get('data_type', '').upper()
        target_type = target_col_profile.get('data_type', '').upper()
        
        type_risk = 0
        if source_type != target_type:
            if self._is_lossy_conversion(source_type, target_type):
                type_risk = 80
                mitigation_strategies.append("CRITICAL: Lossy type conversion - verify data integrity")
            elif self._requires_validation(source_type, target_type):
                type_risk = 50
                mitigation_strategies.append("Validate all converted values post-migration")
            else:
                type_risk = 20
                mitigation_strategies.append("Standard type conversion - low risk")
        
        risk_factors['data_type_risk'] = type_risk
        
        # Factor 3: Key column risk
        key_risk = 0
        if source_col_profile.get('primary_key') or source_col_profile.get('foreign_key'):
            key_risk = 60
            mitigation_strategies.append("Key column - ensure referential integrity")
            
            if conf_risk > 20:
                key_risk = 90
                mitigation_strategies.append("CRITICAL: Low confidence on key column")
        
        risk_factors['key_column_risk'] = key_risk
        
        # Factor 4: Null handling risk
        source_null_pct = source_col_profile.get('null_percentage', 0)
        target_nullable = target_col_profile.get('nullable', True)
        
        null_risk = 0
        if source_null_pct > 0 and not target_nullable:
            null_risk = min(source_null_pct * 2, 100)
            mitigation_strategies.append(f"Target column not nullable but source has {source_null_pct:.1f}% nulls")
        elif source_null_pct > 50:
            null_risk = 40
            mitigation_strategies.append("High null percentage - verify data quality")
        
        risk_factors['null_handling_risk'] = null_risk
        
        # Factor 5: Transformation complexity risk
        transform_risk = 0
        if mapping.get('requires_transformation'):
            transform_type = mapping.get('transformation_type', '')
            
            if transform_type in ['field_split', 'field_merge']:
                transform_risk = 60
                mitigation_strategies.append("Complex transformation - validate output format")
            elif transform_type == 'date_format':
                transform_risk = 30
                mitigation_strategies.append("Date format conversion - verify parsing")
            else:
                transform_risk = 15
        
        risk_factors['transformation_risk'] = transform_risk
        
        # Calculate overall risk score (weighted average)
        overall_risk = (
            risk_factors['confidence_risk'] * self.risk_weights['confidence'] +
            risk_factors['data_type_risk'] * self.risk_weights['data_type_mismatch'] +
            risk_factors['key_column_risk'] * self.risk_weights['key_column'] +
            risk_factors['null_handling_risk'] * self.risk_weights['null_handling'] +
            risk_factors['transformation_risk'] * self.risk_weights['transformation_complexity']
        )
        
        # Determine risk level
        if overall_risk >= 70:
            risk_level = 'critical'
        elif overall_risk >= 50:
            risk_level = 'high'
        elif overall_risk >= 30:
            risk_level = 'medium'
        else:
            risk_level = 'low'
        
        # Calculate confidence impact
        confidence_impact = min(overall_risk / 100 * 0.5, 0.5)  # Max 50% impact
        
        mapping_id = f"{mapping['source_table']}.{mapping['source_column']}"
        
        return RiskAssessment(
            mapping_id=mapping_id,
            overall_risk_score=overall_risk,
            risk_level=risk_level,
            risk_factors=risk_factors,
            mitigation_strategies=mitigation_strategies,
            confidence_impact=confidence_impact
        )
    
    def _is_lossy_conversion(self, source_type: str, target_type: str) -> bool:
        """Check if type conversion is lossy"""
        lossy_conversions = [
            ('FLOAT', 'INTEGER'),
            ('REAL', 'INTEGER'),
            ('TEXT', 'INTEGER'),
            ('VARCHAR', 'INTEGER'),
            ('DECIMAL', 'INTEGER')
        ]
        
        for src, tgt in lossy_conversions:
            if src in source_type and tgt in target_type:
                return True
        
        return False
    
    def _requires_validation(self, source_type: str, target_type: str) -> bool:
        """Check if conversion requires validation"""
        validate_conversions = [
            ('TEXT', 'DATE'),
            ('VARCHAR', 'DATE'),
            ('TEXT', 'NUMERIC'),
            ('VARCHAR', 'NUMERIC')
        ]
        
        for src, tgt in validate_conversions:
            if src in source_type and tgt in target_type:
                return True
        
        return False
    
    def generate_risk_report(self, assessments: List[RiskAssessment]) -> Dict:
        """Generate overall risk report"""
        logger.subsection("Generating Risk Assessment Report")
        
        critical = [a for a in assessments if a.risk_level == 'critical']
        high = [a for a in assessments if a.risk_level == 'high']
        medium = [a for a in assessments if a.risk_level == 'medium']
        low = [a for a in assessments if a.risk_level == 'low']
        
        avg_risk = sum(a.overall_risk_score for a in assessments) / len(assessments) if assessments else 0
        
        report = {
            'summary': {
                'total_mappings': len(assessments),
                'average_risk_score': avg_risk,
                'critical_risk_count': len(critical),
                'high_risk_count': len(high),
                'medium_risk_count': len(medium),
                'low_risk_count': len(low)
            },
            'critical_mappings': [a.to_dict() for a in critical],
            'high_risk_mappings': [a.to_dict() for a in high],
            'recommendations': self._generate_recommendations(assessments)
        }
        
        logger.success(f"Risk assessment complete: {len(critical)} critical, {len(high)} high risk")
        
        return report
    
    def _generate_recommendations(self, assessments: List[RiskAssessment]) -> List[str]:
        """Generate overall recommendations"""
        recommendations = []
        
        critical_count = sum(1 for a in assessments if a.risk_level == 'critical')
        high_count = sum(1 for a in assessments if a.risk_level == 'high')
        
        if critical_count > 0:
            recommendations.append(f"⚠ CRITICAL: {critical_count} mappings require immediate review")
            recommendations.append("Do not proceed with migration until critical issues are resolved")
        
        if high_count > 5:
            recommendations.append(f"⚠ {high_count} high-risk mappings detected")
            recommendations.append("Consider phased migration approach with validation checkpoints")
        
        if critical_count == 0 and high_count == 0:
            recommendations.append("✓ Risk profile is acceptable for automated migration")
            recommendations.append("Proceed with standard validation and monitoring")
        
        return recommendations
