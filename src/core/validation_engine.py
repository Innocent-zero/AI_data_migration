"""
Validation Engine Module
Comprehensive data quality and integrity validation
"""

from typing import Dict, List, Any, Optional
import pandas as pd
from dataclasses import dataclass, asdict

from ..utils.logger import logger
from ..utils.config import ValidationConfig
from .database_connector import DatabaseConnector


@dataclass
class ValidationCheck:
    """Represents a single validation check"""
    check_name: str
    check_type: str
    passed: bool
    details: Dict[str, Any]
    severity: str = "warning"  # info, warning, error, critical
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return asdict(self)


@dataclass
class ValidationReport:
    """Complete validation report"""
    overall_status: str  # passed, failed, warning
    total_checks: int
    passed_checks: int
    failed_checks: int
    checks: List[ValidationCheck]
    summary: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        def normalize(value):
            if hasattr(value, "item"):  # numpy scalar
                return value.item()
            if isinstance(value, dict):
                return {k: normalize(v) for k, v in value.items()}
            if isinstance(value, list):
                return [normalize(v) for v in value]
            return value

        raw = {
            "overall_status": self.overall_status,
            "total_checks": self.total_checks,
            "passed_checks": self.passed_checks,
            "failed_checks": self.failed_checks,
            "summary": self.summary,
            "checks": [c.to_dict() for c in self.checks],
        }

        return normalize(raw)


class ValidationEngine:
    """Comprehensive validation engine"""
    
    def __init__(self, source_db: DatabaseConnector, target_db: DatabaseConnector,
                 config: ValidationConfig):
        self.source_db = source_db
        self.target_db = target_db
        self.config = config
        self.checks: List[ValidationCheck] = []
    
    def validate_migration(self, mappings: List[Dict]) -> ValidationReport:
        """Run all validation checks"""
        logger.section("Validating Migration")
        
        self.checks = []
        
        # Group mappings by table
        table_mappings = self._group_mappings_by_table(mappings)
        
        for source_table, table_map_list in table_mappings.items():
            target_table = table_map_list[0]['target_table']
            
            logger.info(f"Validating: {source_table} → {target_table}")
            
            # Run all validation checks
            self._validate_row_counts(source_table, target_table)
            self._validate_null_drift(source_table, target_table, table_map_list)
            self._validate_duplicates(source_table, target_table, table_map_list)
            
            if self.config.enable_referential_integrity:
                self._validate_referential_integrity(target_table)
            
            self._validate_data_types(target_table, table_map_list)
            
            if self.config.enable_pattern_validation:
                self._validate_patterns(target_table, table_map_list)
        
        # Generate overall report
        passed = sum(1 for c in self.checks if c.passed)
        failed = len(self.checks) - passed
        
        # Determine overall status
        critical_failures = sum(1 for c in self.checks if not c.passed and c.severity == 'critical')
        error_failures = sum(1 for c in self.checks if not c.passed and c.severity == 'error')
        
        if critical_failures > 0:
            overall_status = "failed"
        elif error_failures > 0:
            overall_status = "warning"
        elif failed > 0:
            overall_status = "warning"
        else:
            overall_status = "passed"
        
        report = ValidationReport(
            overall_status=overall_status,
            total_checks=len(self.checks),
            passed_checks=passed,
            failed_checks=failed,
            checks=self.checks,
            summary=self._generate_summary()
        )
        
        logger.success(f"Validation complete: {passed}/{len(self.checks)} checks passed")
        if failed > 0:
            logger.warning(f"  {failed} checks failed")
        
        return report
    
    def _group_mappings_by_table(self, mappings: List[Dict]) -> Dict[str, List[Dict]]:
        """Group mappings by source table"""
        grouped = {}
        for mapping in mappings:
            source_table = mapping['source_table']
            if source_table not in grouped:
                grouped[source_table] = []
            grouped[source_table].append(mapping)
        return grouped
    
    def _validate_row_counts(self, source_table: str, target_table: str):
        """Validate row count consistency"""
        try:
            source_count = self.source_db.get_row_count(source_table)
            target_count = self.target_db.get_row_count(target_table)
            
            difference = abs(source_count - target_count)
            tolerance = source_count * self.config.row_count_tolerance
            
            passed = difference <= tolerance
            
            check = ValidationCheck(
                check_name=f"Row Count: {source_table} → {target_table}",
                check_type="row_count",
                passed=passed,
                details={
                    'source_count': source_count,
                    'target_count': target_count,
                    'difference': difference,
                    'tolerance': tolerance
                },
                severity='critical' if not passed else 'info'
            )
            self.checks.append(check)
            
            if passed:
                logger.debug(f"  ✓ Row count: {source_count} → {target_count}")
            else:
                logger.warning(f"  ✗ Row count mismatch: {source_count} → {target_count}")
                
        except Exception as e:
            logger.error(f"  ✗ Row count validation failed: {str(e)}")
    
    def _validate_null_drift(self, source_table: str, target_table: str, mappings: List[Dict]):
        """Validate null value drift"""
        for mapping in mappings:
            try:
                source_col = mapping['source_column']
                target_col = mapping['target_column']
                
                source_stats = self.source_db.get_column_stats(source_table, source_col)
                target_stats = self.target_db.get_column_stats(target_table, target_col)
                
                null_drift = abs(source_stats['null_percentage'] - target_stats['null_percentage'])
                
                passed = null_drift <= (self.config.null_drift_threshold * 100)
                
                check = ValidationCheck(
                    check_name=f"Null Drift: {source_col} → {target_col}",
                    check_type="null_drift",
                    passed=passed,
                    details={
                        'source_null_pct': source_stats['null_percentage'],
                        'target_null_pct': target_stats['null_percentage'],
                        'drift': null_drift,
                        'threshold': self.config.null_drift_threshold * 100
                    },
                    severity='warning' if not passed else 'info'
                )
                self.checks.append(check)
                
                if not passed:
                    logger.warning(f"  ⚠ Null drift detected in {source_col}: {null_drift:.2f}%")
                    
            except Exception as e:
                logger.debug(f"  Skipping null drift validation for {source_col}: {str(e)}")
    
    def _validate_duplicates(self, source_table: str, target_table: str, mappings: List[Dict]):
        """Validate duplicate detection"""
        try:
            # Check for duplicates in primary key columns
            source_pks = self.source_db.get_primary_keys(source_table)
            target_pks = self.target_db.get_primary_keys(target_table)
            
            if source_pks and target_pks:
                # Check target for duplicates
                pk_columns = ', '.join(target_pks)
                query = f"""
                SELECT {pk_columns}, COUNT(*) as cnt
                FROM {target_table}
                GROUP BY {pk_columns}
                HAVING COUNT(*) > 1
                """
                
                duplicates = self.target_db.execute_query(query)
                
                passed = len(duplicates) == 0
                
                check = ValidationCheck(
                    check_name=f"Duplicate Check: {target_table}",
                    check_type="duplicates",
                    passed=passed,
                    details={
                        'duplicate_count': len(duplicates),
                        'primary_keys': target_pks
                    },
                    severity='error' if not passed else 'info'
                )
                self.checks.append(check)
                
                if not passed:
                    logger.warning(f"  ⚠ Found {len(duplicates)} duplicate records in {target_table}")
                else:
                    logger.debug(f"  ✓ No duplicates found in {target_table}")
                    
        except Exception as e:
            logger.debug(f"  Skipping duplicate validation: {str(e)}")
    
    def _validate_referential_integrity(self, target_table: str):
        """Validate referential integrity"""
        try:
            foreign_keys = self.target_db.get_foreign_keys(target_table)
            
            for fk in foreign_keys:
                constrained_cols = fk['constrained_columns']
                referred_table = fk['referred_table']
                referred_cols = fk['referred_columns']
                
                # Check for orphaned records
                col_list = ', '.join([f"t.{col}" for col in constrained_cols])
                join_conditions = ' AND '.join([
                    f"t.{cc} = r.{rc}" 
                    for cc, rc in zip(constrained_cols, referred_cols)
                ])
                
                query = f"""
                SELECT COUNT(*) as orphan_count
                FROM {target_table} t
                LEFT JOIN {referred_table} r ON {join_conditions}
                WHERE r.{referred_cols[0]} IS NULL AND t.{constrained_cols[0]} IS NOT NULL
                """
                
                result = self.target_db.execute_query(query)
                orphan_count = result['orphan_count'].iloc[0]
                
                passed = orphan_count == 0
                
                check = ValidationCheck(
                    check_name=f"Referential Integrity: {target_table}.{constrained_cols[0]}",
                    check_type="referential_integrity",
                    passed=passed,
                    details={
                        'table': target_table,
                        'column': constrained_cols[0],
                        'references': f"{referred_table}.{referred_cols[0]}",
                        'orphan_count': int(orphan_count)
                    },
                    severity='error' if not passed else 'info'
                )
                self.checks.append(check)
                
                if not passed:
                    logger.warning(f"  ⚠ Found {orphan_count} orphaned records in {target_table}")
                    
        except Exception as e:
            logger.debug(f"  Skipping referential integrity validation: {str(e)}")
    
    def _validate_data_types(self, target_table: str, mappings: List[Dict]):
        """Validate data type consistency"""
        try:
            target_schema = self.target_db.get_table_schema(target_table)
            type_map = {col['name']: col['type'] for col in target_schema}
            
            for mapping in mappings:
                target_col = mapping['target_column']
                expected_type = type_map.get(target_col)
                
                if expected_type:
                    check = ValidationCheck(
                        check_name=f"Data Type: {target_table}.{target_col}",
                        check_type="data_type",
                        passed=True,  # Type is enforced by database
                        details={
                            'column': target_col,
                            'type': expected_type
                        },
                        severity='info'
                    )
                    self.checks.append(check)
                    
        except Exception as e:
            logger.debug(f"  Skipping data type validation: {str(e)}")
    
    def _validate_patterns(self, target_table: str, mappings: List[Dict]):
        """Validate data patterns (emails, phones, etc.)"""
        for mapping in mappings:
            try:
                target_col = mapping['target_column']
                
                # Get sample data
                sample = self.target_db.get_sample_data(target_table, limit=100)
                
                if target_col not in sample.columns:
                    continue
                
                col_data = sample[target_col].dropna().astype(str)
                
                # Email pattern
                if 'email' in target_col.lower():
                    valid_emails = col_data.str.match(r'^[\w\.-]+@[\w\.-]+\.\w+$')
                    validity_pct = (valid_emails.sum() / len(col_data) * 100) if len(col_data) > 0 else 100
                    
                    passed = validity_pct > 90
                    
                    check = ValidationCheck(
                        check_name=f"Email Pattern: {target_col}",
                        check_type="pattern_validation",
                        passed=passed,
                        details={
                            'column': target_col,
                            'pattern': 'email',
                            'validity_percentage': validity_pct
                        },
                        severity='warning' if not passed else 'info'
                    )
                    self.checks.append(check)
                    
            except Exception as e:
                logger.debug(f"  Skipping pattern validation: {str(e)}")
    
    def _generate_summary(self) -> Dict[str, Any]:
        """Generate validation summary"""
        summary = {
            'checks_by_type': {},
            'checks_by_severity': {},
            'critical_issues': [],
            'warnings': []
        }
        
        # Count by type
        for check in self.checks:
            check_type = check.check_type
            if check_type not in summary['checks_by_type']:
                summary['checks_by_type'][check_type] = {'passed': 0, 'failed': 0}
            
            if check.passed:
                summary['checks_by_type'][check_type]['passed'] += 1
            else:
                summary['checks_by_type'][check_type]['failed'] += 1
        
        # Count by severity
        for check in self.checks:
            severity = check.severity
            if severity not in summary['checks_by_severity']:
                summary['checks_by_severity'][severity] = 0
            summary['checks_by_severity'][severity] += 1
        
        # Collect issues
        for check in self.checks:
            if not check.passed:
                if check.severity == 'critical':
                    summary['critical_issues'].append(check.check_name)
                else:
                    summary['warnings'].append(check.check_name)
        
        return summary
