"""
Schema Discovery Module
Discovers and profiles database schemas with detailed statistics
"""

from typing import Dict, List, Any
import pandas as pd
from dataclasses import dataclass, asdict

from ..utils.logger import logger
from .database_connector import DatabaseConnector


@dataclass
class ColumnProfile:
    """Detailed profile of a single column"""
    name: str
    data_type: str
    nullable: bool
    primary_key: bool
    foreign_key: bool
    total_count: int
    non_null_count: int
    null_count: int
    null_percentage: float
    distinct_count: int
    cardinality: float
    sample_values: List[Any]
    value_patterns: List[str]
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return asdict(self)


@dataclass
class TableProfile:
    """Detailed profile of a database table"""
    name: str
    row_count: int
    column_count: int
    columns: List[ColumnProfile]
    primary_keys: List[str]
    foreign_keys: List[Dict[str, Any]]
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            'name': self.name,
            'row_count': self.row_count,
            'column_count': self.column_count,
            'columns': [col.to_dict() for col in self.columns],
            'primary_keys': self.primary_keys,
            'foreign_keys': self.foreign_keys
        }


@dataclass
class SchemaProfile:
    """Complete schema profile for a database"""
    database_name: str
    table_count: int
    tables: List[TableProfile]
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            'database_name': self.database_name,
            'table_count': self.table_count,
            'tables': [table.to_dict() for table in self.tables]
        }


class SchemaDiscovery:
    """Discovers and profiles database schemas"""
    
    def __init__(self, db_connector: DatabaseConnector):
        self.db = db_connector
    
    def discover_schema(self) -> SchemaProfile:
        """Discover and profile the complete database schema"""
        logger.subsection(f"Discovering Schema: {self.db.config.database}")
        
        tables = self.db.get_tables()
        logger.info(f"Found {len(tables)} tables")
        
        table_profiles = []
        for table_name in tables:
            logger.debug(f"Profiling table: {table_name}")
            table_profile = self._profile_table(table_name)
            table_profiles.append(table_profile)
            logger.debug(f"  ✓ {table_name}: {table_profile.row_count} rows, {table_profile.column_count} columns")
        
        schema = SchemaProfile(
            database_name=self.db.config.database,
            table_count=len(table_profiles),
            tables=table_profiles
        )
        
        logger.success(f"Schema discovery complete: {schema.table_count} tables profiled")
        return schema
    
    def _profile_table(self, table_name: str) -> TableProfile:
        """Profile a single table"""
        # Get basic schema info
        schema_cols = self.db.get_table_schema(table_name)
        primary_keys = self.db.get_primary_keys(table_name)
        foreign_keys = self.db.get_foreign_keys(table_name)
        row_count = self.db.get_row_count(table_name)
        
        # Profile each column
        column_profiles = []
        for col_info in schema_cols:
            col_profile = self._profile_column(table_name, col_info, primary_keys, foreign_keys)
            column_profiles.append(col_profile)
        
        return TableProfile(
            name=table_name,
            row_count=row_count,
            column_count=len(column_profiles),
            columns=column_profiles,
            primary_keys=primary_keys,
            foreign_keys=foreign_keys
        )
    
    def _profile_column(self, table_name: str, col_info: Dict, 
                       primary_keys: List[str], foreign_keys: List[Dict]) -> ColumnProfile:
        """Profile a single column with detailed statistics"""
        col_name = col_info['name']
        
        # Get statistical info
        stats = self.db.get_column_stats(table_name, col_name)
        
        # Get sample data
        sample_df = self.db.get_sample_data(table_name, limit=100)
        sample_values = sample_df[col_name].dropna().head(10).tolist() if col_name in sample_df.columns else []
        
        # Detect value patterns
        patterns = self._detect_patterns(sample_df[col_name] if col_name in sample_df.columns else pd.Series())
        
        # Check if foreign key
        is_fk = any(col_name in fk['constrained_columns'] for fk in foreign_keys)
        
        return ColumnProfile(
            name=col_name,
            data_type=col_info['type'],
            nullable=col_info['nullable'],
            primary_key=col_name in primary_keys,
            foreign_key=is_fk,
            total_count=stats['total_count'],
            non_null_count=stats['non_null_count'],
            null_count=stats['null_count'],
            null_percentage=stats['null_percentage'],
            distinct_count=stats['distinct_count'],
            cardinality=stats['cardinality'],
            sample_values=sample_values,
            value_patterns=patterns
        )
    
    def _detect_patterns(self, series: pd.Series) -> List[str]:
        """Detect common data patterns in a column"""
        patterns = []
        
        if len(series) == 0:
            return patterns
        
        sample = series.dropna().astype(str).head(50)
        
        # Email pattern
        if sample.str.contains(r'^[\w\.-]+@[\w\.-]+\.\w+$', regex=True).any():
            patterns.append("email")
        
        # Phone pattern
        if sample.str.contains(r'^\+?[\d\s\-\(\)]+$', regex=True).any():
            patterns.append("phone")
        
        # Date patterns
        if sample.str.contains(r'^\d{4}-\d{2}-\d{2}', regex=True).any():
            patterns.append("date_iso")
        elif sample.str.contains(r'^\d{2}/\d{2}/\d{4}', regex=True).any():
            patterns.append("date_us")
        
        # Numeric patterns
        if sample.str.contains(r'^\d+$', regex=True).all():
            patterns.append("numeric")
        
        # Currency
        if sample.str.contains(r'^[\$€£]\d+', regex=True).any():
            patterns.append("currency")
        
        # URL
        if sample.str.contains(r'^https?://', regex=True).any():
            patterns.append("url")
        
        # Name pattern (capitalized words)
        if sample.str.contains(r'^[A-Z][a-z]+(\s[A-Z][a-z]+)+$', regex=True).any():
            patterns.append("full_name")
        
        return patterns
    
    def compare_schemas(self, other_schema: SchemaProfile) -> Dict[str, Any]:
        """Compare two schemas and identify differences"""
        logger.subsection("Comparing Schemas")
        
        source_schema = self.discover_schema()
        
        source_tables = {t.name for t in source_schema.tables}
        target_tables = {t.name for t in other_schema.tables}
        
        comparison = {
            'source_database': source_schema.database_name,
            'target_database': other_schema.database_name,
            'source_table_count': len(source_tables),
            'target_table_count': len(target_tables),
            'common_tables': list(source_tables & target_tables),
            'source_only_tables': list(source_tables - target_tables),
            'target_only_tables': list(target_tables - source_tables),
            'table_differences': []
        }
        
        # Compare common tables
        for table_name in comparison['common_tables']:
            source_table = next(t for t in source_schema.tables if t.name == table_name)
            target_table = next(t for t in other_schema.tables if t.name == table_name)
            
            source_cols = {c.name for c in source_table.columns}
            target_cols = {c.name for c in target_table.columns}
            
            table_diff = {
                'table_name': table_name,
                'source_columns': len(source_cols),
                'target_columns': len(target_cols),
                'common_columns': list(source_cols & target_cols),
                'source_only_columns': list(source_cols - target_cols),
                'target_only_columns': list(target_cols - source_cols)
            }
            comparison['table_differences'].append(table_diff)
        
        logger.info(f"Common tables: {len(comparison['common_tables'])}")
        logger.info(f"Source-only tables: {len(comparison['source_only_tables'])}")
        logger.info(f"Target-only tables: {len(comparison['target_only_tables'])}")
        
        return comparison