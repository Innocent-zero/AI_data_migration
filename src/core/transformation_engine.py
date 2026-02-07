"""
Transformation Engine Module
Handles data transformations during migration
"""

from typing import Dict, List, Any, Callable
import pandas as pd
import numpy as np
from datetime import datetime
from dataclasses import dataclass, asdict

from ..utils.logger import logger
from ..utils.config import TransformationConfig


@dataclass
class TransformationRule:
    """Represents a single transformation rule"""
    name: str
    rule_type: str  # type_conversion, date_format, field_split, field_merge, value_standardization
    source_column: str
    target_column: str
    parameters: Dict[str, Any]
    before_examples: List[Any]
    after_examples: List[Any]
    success_count: int = 0
    failure_count: int = 0
    failed_examples: List[Dict[str, Any]] = None
    
    def __post_init__(self):
        if self.failed_examples is None:
            self.failed_examples = []
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return asdict(self)


class TransformationEngine:
    """Handles all data transformations"""
    
    def __init__(self, config: TransformationConfig):
        self.config = config
        self.rules: List[TransformationRule] = []
        self.transformers: Dict[str, Callable] = {
            'type_conversion': self._convert_type,
            'date_format': self._normalize_date,
            'field_split': self._split_field,
            'field_merge': self._merge_fields,
            'value_standardization': self._standardize_value,
            'null_handling': self._handle_nulls,
            'trim_whitespace': self._trim_whitespace
        }
    
    def add_rule(self, rule: TransformationRule):
        """Add a transformation rule"""
        self.rules.append(rule)
        logger.debug(f"Added transformation rule: {rule.name}")
    
    def transform_data(self, data: pd.DataFrame, mappings: List[Dict]) -> pd.DataFrame:
        """Apply transformations to data based on mappings"""
        logger.subsection("Applying Data Transformations")
        
        # FIX: Create copy to avoid modifying source
        transformed = data.copy()
        
        for mapping in mappings:
            # FIX: Only transform if explicitly required and validated
            if not mapping.get('requires_transformation'):
                continue
            
            source_col = mapping['source_column']
            target_col = mapping.get('target_column', source_col)
            transform_type = mapping.get('transformation_type')
            
            if not transform_type or transform_type not in self.transformers:
                continue
            
            # FIX: Validate type compatibility before transform
            if not self._validate_transform_safety(transformed, source_col, mapping):
                logger.warning(f"  ✗ Unsafe transformation skipped: {source_col} ({transform_type})")
                continue
            
            logger.debug(f"Transforming {source_col} → {target_col} ({transform_type})")
            
            try:
                # Get sample before transformation
                before_samples = transformed[source_col].head(3).tolist()
                
                # FIX: Apply transformation safely
                result_series = self.transformers[transform_type](
                    transformed[source_col].copy(),
                    mapping
                )
                
                # FIX: Only assign if transformation succeeded
                if result_series is not None:
                    transformed[target_col] = result_series
                    
                    # Get sample after transformation
                    after_samples = transformed[target_col].head(3).tolist()
                    
                    # Create transformation rule
                    rule = TransformationRule(
                        name=f"{source_col}_to_{target_col}",
                        rule_type=transform_type,
                        source_column=source_col,
                        target_column=target_col,
                        parameters=mapping.get('reasoning', {}),
                        before_examples=before_samples,
                        after_examples=after_samples,
                        success_count=len(transformed),
                        failure_count=0
                    )
                    self.add_rule(rule)
                    
                    logger.success(f"  ✓ {source_col} → {target_col}")
                
            except Exception as e:
                logger.error(f"  ✗ Failed to transform {source_col}: {str(e)}")
                # FIX: Continue safely without this transformation
                continue
        
        # Apply standard transformations
        transformed = self._apply_standard_transforms(transformed)
        
        logger.success(f"Transformations complete: {len(self.rules)} rules applied")
        return transformed
    
    def _validate_transform_safety(self, df: pd.DataFrame, source_col: str, 
                                   mapping: Dict) -> bool:
        """FIX: Validate transformation can be applied safely"""
        if source_col not in df.columns:
            return False
        
        transform_type = mapping.get('transformation_type')
        
        # Type conversion safety check
        if transform_type == 'type_conversion':
            target_type = mapping.get('target_data_type', '').upper()
            source_dtype = str(df[source_col].dtype)
            
            # Don't convert if types are already compatible
            if 'int' in target_type and 'int' in source_dtype:
                return False
            if 'float' in target_type and 'float' in source_dtype:
                return False
        
        return True
    
    def _convert_type(self, series: pd.Series, mapping: Dict) -> pd.Series:
        """Convert data type"""
        target_type = mapping.get('target_data_type', 'str')
        
        try:
            if 'int' in target_type.lower():
                # FIX: Safe integer conversion
                return pd.to_numeric(series, errors='coerce').astype('Int64')
            elif 'float' in target_type.lower() or 'real' in target_type.lower():
                return pd.to_numeric(series, errors='coerce')
            elif 'bool' in target_type.lower():
                return series.astype(bool)
            else:
                return series.astype(str)
        except Exception as e:
            logger.warning(f"Type conversion failed: {str(e)}")
            return series
    
    def _normalize_date(self, series: pd.Series, mapping: Dict) -> pd.Series:
        """Normalize date format"""
        try:
            # Try to parse dates
            dates = pd.to_datetime(series, errors='coerce')
            # Format to standard
            return dates.dt.strftime(self.config.date_format)
        except Exception as e:
            logger.warning(f"Date normalization failed: {str(e)}")
            return series
    
    def _split_field(self, series: pd.Series, mapping: Dict) -> pd.Series:
        """Split a field into multiple parts"""
        delimiter = mapping.get('split_delimiter', ' ')
        part_index = mapping.get('split_part_index', 0)
        
        try:
            return series.str.split(delimiter).str[part_index]
        except Exception as e:
            logger.warning(f"Field split failed: {str(e)}")
            return series
    
    def _merge_fields(self, series: pd.Series, mapping: Dict) -> pd.Series:
        """Merge multiple fields (placeholder - needs multiple series)"""
        # This would need to be called differently with multiple source columns
        return series
    
    def _standardize_value(self, series: pd.Series, mapping: Dict) -> pd.Series:
        """Standardize values (e.g., lowercase, uppercase, trim)"""
        standardization = mapping.get('standardization_type', 'lowercase')
        
        try:
            if standardization == 'lowercase':
                return series.str.lower()
            elif standardization == 'uppercase':
                return series.str.upper()
            elif standardization == 'title':
                return series.str.title()
            elif standardization == 'trim':
                return series.str.strip()
            else:
                return series
        except Exception:
            return series
    
    def _handle_nulls(self, series: pd.Series, mapping: Dict) -> pd.Series:
        """Handle null values"""
        strategy = mapping.get('null_strategy', 'keep')
        
        if strategy == 'fill_default':
            default_value = mapping.get('default_value', '')
            return series.fillna(default_value)
        elif strategy == 'fill_mean':
            return series.fillna(series.mean())
        elif strategy == 'drop':
            return series.dropna()
        else:
            return series
    
    def _trim_whitespace(self, series: pd.Series, mapping: Dict) -> pd.Series:
        """Trim whitespace from string values"""
        try:
            return series.str.strip()
        except Exception:
            return series
    
    def _apply_standard_transforms(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply standard transformations to all string columns"""
        logger.debug("Applying standard transformations...")
        
        for col in df.columns:
            if df[col].dtype == 'object':
                # Trim whitespace
                df[col] = df[col].str.strip() if hasattr(df[col], 'str') else df[col]
        
        return df
    
    def get_transformation_report(self) -> Dict[str, Any]:
        """Generate transformation report"""
        return {
            'total_rules': len(self.rules),
            'rules': [rule.to_dict() for rule in self.rules],
            'summary': {
                'type_conversions': sum(1 for r in self.rules if r.rule_type == 'type_conversion'),
                'date_normalizations': sum(1 for r in self.rules if r.rule_type == 'date_format'),
                'field_splits': sum(1 for r in self.rules if r.rule_type == 'field_split'),
                'value_standardizations': sum(1 for r in self.rules if r.rule_type == 'value_standardization')
            }
        }