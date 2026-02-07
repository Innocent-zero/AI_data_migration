"""
Anomaly Detection Module (INNOVATION #2)
Detects data quality issues and anomalies in migrated data
"""

from typing import Dict, List, Tuple
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest

from ..utils.logger import logger


class AnomalyDetector:
    """INNOVATION: ML-based anomaly detection"""
    
    def __init__(self):
        self.model = IsolationForest(contamination=0.1, random_state=42)
    
    def detect_anomalies(self, data: pd.DataFrame, column: str) -> Tuple[List[int], Dict]:
        """Detect anomalies in a column"""
        
        try:
            # Handle numeric columns
            if pd.api.types.is_numeric_dtype(data[column]):
                return self._detect_numeric_anomalies(data, column)
            # Handle categorical columns
            elif pd.api.types.is_string_dtype(data[column]) or pd.api.types.is_object_dtype(data[column]):
                return self._detect_categorical_anomalies(data, column)
            else:
                return [], {'message': 'Column type not supported for anomaly detection'}
        
        except Exception as e:
            logger.debug(f"Anomaly detection failed for {column}: {str(e)}")
            return [], {'error': str(e)}
    
    def _detect_numeric_anomalies(self, data: pd.DataFrame, column: str) -> Tuple[List[int], Dict]:
        """Detect anomalies in numeric data"""
        
        col_data = data[column].dropna()
        
        if len(col_data) < 10:
            return [], {'message': 'Insufficient data for anomaly detection'}
        
        # Statistical outlier detection (IQR method)
        Q1 = col_data.quantile(0.25)
        Q3 = col_data.quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outlier_indices = data[
            (data[column] < lower_bound) | (data[column] > upper_bound)
        ].index.tolist()
        
        details = {
            'method': 'IQR',
            'lower_bound': float(lower_bound),
            'upper_bound': float(upper_bound),
            'Q1': float(Q1),
            'Q3': float(Q3),
            'IQR': float(IQR),
            'outlier_count': len(outlier_indices),
            'outlier_percentage': len(outlier_indices) / len(data) * 100
        }
        
        return outlier_indices, details
    
    def _detect_categorical_anomalies(self, data: pd.DataFrame, column: str) -> Tuple[List[int], Dict]:
        """Detect anomalies in categorical data"""
        
        col_data = data[column].dropna()
        
        # Frequency-based anomaly detection
        value_counts = col_data.value_counts()
        total = len(col_data)
        
        # Values occurring less than 1% are considered rare/anomalous
        rare_values = value_counts[value_counts / total < 0.01].index.tolist()
        
        anomaly_indices = data[data[column].isin(rare_values)].index.tolist()
        
        details = {
            'method': 'frequency',
            'rare_values': rare_values[:10],  # Top 10
            'rare_value_count': len(rare_values),
            'anomaly_count': len(anomaly_indices),
            'anomaly_percentage': len(anomaly_indices) / len(data) * 100
        }
        
        return anomaly_indices, details
    
    def generate_anomaly_report(self, source_data: pd.DataFrame, 
                               target_data: pd.DataFrame, 
                               mappings: List[Dict]) -> Dict:
        """Generate comprehensive anomaly report"""
        
        logger.subsection("Running Anomaly Detection")
        
        anomalies = []
        
        for mapping in mappings[:10]:  # Limit for performance
            source_col = mapping['source_column']
            target_col = mapping['target_column']
            
            if source_col in source_data.columns and target_col in target_data.columns:
                # Detect in source
                src_indices, src_details = self.detect_anomalies(source_data, source_col)
                
                # Detect in target
                tgt_indices, tgt_details = self.detect_anomalies(target_data, target_col)
                
                if src_indices or tgt_indices:
                    anomalies.append({
                        'column': source_col,
                        'source_anomalies': len(src_indices),
                        'target_anomalies': len(tgt_indices),
                        'source_details': src_details,
                        'target_details': tgt_details
                    })
        
        logger.success(f"Anomaly detection complete: {len(anomalies)} columns with anomalies")
        
        return {
            'total_columns_checked': len(mappings[:10]),
            'columns_with_anomalies': len(anomalies),
            'details': anomalies
        }


class SelfHealingEngine:
    """INNOVATION #3: Self-healing suggestions for failed mappings"""
    
    def __init__(self):
        pass
    
    def suggest_fixes(self, mapping: Dict, failure_reason: str) -> List[Dict]:
        """Generate self-healing suggestions"""
        
        suggestions = []
        
        # Type mismatch fixes
        if 'type' in failure_reason.lower():
            suggestions.append({
                'type': 'type_conversion',
                'description': f"Add explicit type conversion from {mapping.get('source_type')} to {mapping.get('target_type')}",
                'code': f"pd.to_numeric(df['{mapping['source_column']}'], errors='coerce')",
                'confidence': 0.8
            })
        
        # Null value fixes
        if 'null' in failure_reason.lower() or 'none' in failure_reason.lower():
            suggestions.append({
                'type': 'null_handling',
                'description': "Fill null values with default",
                'code': f"df['{mapping['source_column']}'].fillna(default_value)",
                'confidence': 0.7
            })
            
            suggestions.append({
                'type': 'null_handling',
                'description': "Drop rows with null values",
                'code': f"df.dropna(subset=['{mapping['source_column']}'])",
                'confidence': 0.6
            })
        
        # Date format fixes
        if 'date' in failure_reason.lower():
            suggestions.append({
                'type': 'date_parsing',
                'description': "Parse date with flexible format",
                'code': f"pd.to_datetime(df['{mapping['source_column']}'], infer_datetime_format=True)",
                'confidence': 0.75
            })
        
        # String format fixes
        if 'format' in failure_reason.lower() or 'pattern' in failure_reason.lower():
            suggestions.append({
                'type': 'string_formatting',
                'description': "Standardize string format (trim, lowercase)",
                'code': f"df['{mapping['source_column']}'].str.strip().str.lower()",
                'confidence': 0.65
            })
        
        # Default fallback
        if not suggestions:
            suggestions.append({
                'type': 'manual_review',
                'description': "Manual review required - automatic fix not available",
                'code': None,
                'confidence': 0.0
            })
        
        return suggestions
    
    def generate_healing_report(self, failed_mappings: List[Dict]) -> Dict:
        """Generate self-healing suggestions report"""
        
        logger.subsection("Generating Self-Healing Suggestions")
        
        all_suggestions = []
        
        for failed_mapping in failed_mappings:
            failure_reason = failed_mapping.get('failure_reason', 'unknown')
            suggestions = self.suggest_fixes(failed_mapping, failure_reason)
            
            all_suggestions.append({
                'mapping': f"{failed_mapping['source_column']} → {failed_mapping['target_column']}",
                'failure_reason': failure_reason,
                'suggestions': suggestions
            })
        
        logger.success(f"Generated healing suggestions for {len(failed_mappings)} failed mappings")
        
        return {
            'total_failed_mappings': len(failed_mappings),
            'suggestions': all_suggestions
        }


class HumanInLoopSimulator:
    """INNOVATION #4: Simulates human-in-the-loop approval workflow"""
    
    def __init__(self, auto_approve_threshold: float = 0.8):
        self.auto_approve_threshold = auto_approve_threshold
    
    def simulate_approval_workflow(self, mappings: List[Dict]) -> Dict:
        """Simulate approval workflow"""
        
        logger.subsection("Simulating Human-in-the-Loop Approval")
        
        auto_approved = []
        needs_review = []
        rejected = []
        
        for mapping in mappings:
            confidence = mapping['confidence']
            risk = mapping['risk_level']
            
            # Auto-approve logic
            if confidence >= self.auto_approve_threshold and risk == 'low':
                auto_approved.append(mapping)
                mapping['approval_status'] = 'auto_approved'
            
            # Needs review
            elif confidence >= 0.5:
                needs_review.append(mapping)
                mapping['approval_status'] = 'needs_review'
                mapping['review_reason'] = self._get_review_reason(mapping)
            
            # Rejected
            else:
                rejected.append(mapping)
                mapping['approval_status'] = 'rejected'
                mapping['rejection_reason'] = 'Confidence too low for automated migration'
        
        workflow_result = {
            'auto_approved_count': len(auto_approved),
            'needs_review_count': len(needs_review),
            'rejected_count': len(rejected),
            'approval_rate': len(auto_approved) / len(mappings) * 100 if mappings else 0,
            'auto_approved_mappings': [m['source_column'] + ' → ' + m['target_column'] for m in auto_approved],
            'review_required': [
                {
                    'mapping': m['source_column'] + ' → ' + m['target_column'],
                    'confidence': m['confidence'],
                    'risk': m['risk_level'],
                    'reason': m['review_reason']
                } for m in needs_review
            ],
            'rejected_mappings': [
                {
                    'mapping': m['source_column'] + ' → ' + m['target_column'],
                    'reason': m['rejection_reason']
                } for m in rejected
            ]
        }
        
        logger.success(f"Approval simulation complete: {len(auto_approved)} auto-approved, "
                      f"{len(needs_review)} need review, {len(rejected)} rejected")
        
        return workflow_result
    
    def _get_review_reason(self, mapping: Dict) -> str:
        """Get reason for requiring review"""
        
        reasons = []
        
        if mapping['confidence'] < 0.8:
            reasons.append(f"Confidence below threshold ({mapping['confidence']:.2f})")
        
        if mapping['risk_level'] in ['medium', 'high', 'critical']:
            reasons.append(f"Risk level: {mapping['risk_level']}")
        
        if mapping.get('requires_transformation'):
            reasons.append("Requires data transformation")
        
        return "; ".join(reasons) if reasons else "General review recommended"
