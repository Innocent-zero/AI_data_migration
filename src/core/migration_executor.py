"""
Migration Execution Engine
Enhanced with confidence threshold filtering and proper data type handling
"""

from typing import Dict, List, Any
import pandas as pd
from dataclasses import dataclass, asdict
from datetime import datetime

from ..utils.logger import logger
from ..utils.config import TransformationConfig
from .database_connector import DatabaseConnector
from .transformation_engine import TransformationEngine


@dataclass
class MigrationRecord:
    """Record of a single migration operation"""
    source_table: str
    target_table: str
    rows_attempted: int
    rows_succeeded: int
    rows_failed: int
    rows_skipped: int
    start_time: str
    end_time: str
    duration_seconds: float
    errors: List[Dict[str, Any]]
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return asdict(self)


@dataclass
class MigrationResult:
    """Complete migration result"""
    success: bool
    records: List[MigrationRecord]
    total_rows_attempted: int
    total_rows_succeeded: int
    total_rows_failed: int
    total_rows_skipped: int
    total_duration_seconds: float
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            'success': self.success,
            'records': [r.to_dict() for r in self.records],
            'total_rows_attempted': self.total_rows_attempted,
            'total_rows_succeeded': self.total_rows_succeeded,
            'total_rows_failed': self.total_rows_failed,
            'total_rows_skipped': self.total_rows_skipped,
            'total_duration_seconds': self.total_duration_seconds
        }


class MigrationExecutor:
    """Executes data migration with enhanced safety checks"""
    
    def __init__(self, source_db: DatabaseConnector, target_db: DatabaseConnector,
                 transformation_engine: TransformationEngine, config: TransformationConfig):
        self.source_db = source_db
        self.target_db = target_db
        self.transformer = transformation_engine
        self.config = config
        self.migration_records: List[MigrationRecord] = []
        self.confidence_threshold = 0.7  # Skip mappings below this confidence
    
    def execute_migration(self, mappings: List[Dict], dry_run: bool = False) -> MigrationResult:
        """Execute the complete migration with confidence filtering"""
        logger.section("Executing Data Migration")
        
        if dry_run:
            logger.warning("DRY RUN MODE - No data will be committed")
        
        # FILTER LOW-CONFIDENCE MAPPINGS
        filtered_mappings = [
            m for m in mappings 
            if m.get('confidence', 0) >= self.confidence_threshold
        ]
        
        skipped_count = len(mappings) - len(filtered_mappings)
        if skipped_count > 0:
            logger.warning(f"Skipped {skipped_count} low-confidence mappings (< {self.confidence_threshold})")
        
        overall_start = datetime.now()
        
        # Group mappings by source table
        table_mappings = self._group_mappings_by_table(filtered_mappings)
        
        for source_table, table_map_list in table_mappings.items():
            try:
                record = self._migrate_table(source_table, table_map_list, dry_run)
                self.migration_records.append(record)
            except Exception as e:
                logger.error(f"Failed to migrate table {source_table}: {str(e)}")
                # Create failed record
                error_record = MigrationRecord(
                    source_table=source_table,
                    target_table="unknown",
                    rows_attempted=0,
                    rows_succeeded=0,
                    rows_failed=0,
                    rows_skipped=0,
                    start_time=datetime.now().isoformat(),
                    end_time=datetime.now().isoformat(),
                    duration_seconds=0,
                    errors=[{'error': str(e)}]
                )
                self.migration_records.append(error_record)
        
        overall_end = datetime.now()
        overall_duration = (overall_end - overall_start).total_seconds()
        
        # Calculate totals
        total_attempted = sum(r.rows_attempted for r in self.migration_records)
        total_succeeded = sum(r.rows_succeeded for r in self.migration_records)
        total_failed = sum(r.rows_failed for r in self.migration_records)
        total_skipped = sum(r.rows_skipped for r in self.migration_records)
        
        result = MigrationResult(
            success=total_failed == 0,
            records=self.migration_records,
            total_rows_attempted=total_attempted,
            total_rows_succeeded=total_succeeded,
            total_rows_failed=total_failed,
            total_rows_skipped=total_skipped,
            total_duration_seconds=overall_duration
        )
        
        logger.success(f"Migration complete: {total_succeeded}/{total_attempted} rows migrated successfully")
        if total_skipped > 0:
            logger.info(f"  {total_skipped} duplicate rows skipped")
        if total_failed > 0:
            logger.warning(f"  {total_failed} rows failed")
        logger.info(f"  Duration: {overall_duration:.2f} seconds")
        
        return result
    
    def _group_mappings_by_table(self, mappings: List[Dict]) -> Dict[str, List[Dict]]:
        """Group mappings by source table"""
        grouped = {}
        for mapping in mappings:
            source_table = mapping['source_table']
            if source_table not in grouped:
                grouped[source_table] = []
            grouped[source_table].append(mapping)
        return grouped
    
    def _migrate_table(self, source_table: str, mappings: List[Dict], 
                      dry_run: bool) -> MigrationRecord:
        """Migrate a single table with proper data type handling"""
        logger.info(f"Migrating table: {source_table}")
        
        start_time = datetime.now()
        
        # Get target table
        target_table = mappings[0]['target_table']
        
        # Extract source data
        logger.debug(f"  Extracting data from {source_table}...")
        source_data = self.source_db.get_sample_data(source_table, limit=999999)
        rows_attempted = len(source_data)
        logger.debug(f"  Extracted {rows_attempted} rows")
        
        # Create a copy to avoid in-place modification
        data_to_transform = source_data.copy()
        
        # Transform data
        logger.debug(f"  Transforming data...")
        transformed_data = self.transformer.transform_data(data_to_transform, mappings)
        
        # Map columns
        column_mapping = {m['source_column']: m['target_column'] for m in mappings}
        
        # Select and rename columns for target
        target_columns = [m['target_column'] for m in mappings]
        
        # Create target dataframe
        target_data = pd.DataFrame()
        for source_col, target_col in column_mapping.items():
            if source_col in transformed_data.columns:
                target_data[target_col] = transformed_data[source_col]
        
        # Handle missing target columns (set to NULL)
        for target_col in target_columns:
            if target_col not in target_data.columns:
                target_data[target_col] = None
        
        errors = []
        rows_succeeded = 0
        rows_failed = 0
        rows_skipped = 0
        
        if not dry_run:
            logger.debug(f"  Loading data into {target_table}...")
            try:
                # ENSURE PROPER DATA FORMAT FOR DATABASE INSERT
                # Convert DataFrame to list of dictionaries for safe insertion
                records_to_insert = target_data.to_dict('records')
                
                # Create a new DataFrame from records to ensure proper types
                clean_data = pd.DataFrame(records_to_insert)
                
                # Use idempotent bulk insert
                inserted, skipped = self.target_db.bulk_insert(
                    target_table, 
                    clean_data, 
                    batch_size=self.config.batch_size
                )
                rows_succeeded = inserted
                rows_skipped = skipped
                logger.success(f"  ✓ {rows_succeeded} rows loaded successfully")
                if rows_skipped > 0:
                    logger.info(f"  ⊙ {rows_skipped} duplicate rows skipped")
            except Exception as e:
                # On failure, entire batch is rolled back
                rows_failed = len(target_data)
                errors.append({
                    'error': str(e),
                    'table': target_table,
                    'rows_affected': rows_failed
                })
                logger.error(f"  ✗ Failed to load data: {str(e)}")
        else:
            # DRY RUN - no database writes
            logger.info(f"  [DRY RUN] Would insert {len(target_data)} rows into {target_table}")
            rows_succeeded = len(target_data)
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        record = MigrationRecord(
            source_table=source_table,
            target_table=target_table,
            rows_attempted=rows_attempted,
            rows_succeeded=rows_succeeded,
            rows_failed=rows_failed,
            rows_skipped=rows_skipped,
            start_time=start_time.isoformat(),
            end_time=end_time.isoformat(),
            duration_seconds=duration,
            errors=errors
        )
        
        return record
    
    def rollback_migration(self):
        """Rollback migration (clear target tables)"""
        logger.warning("Rolling back migration...")
        
        for record in self.migration_records:
            if record.rows_succeeded > 0:
                try:
                    self.target_db.truncate_table(record.target_table)
                    logger.info(f"  Rolled back {record.target_table}")
                except Exception as e:
                    logger.error(f"  Failed to rollback {record.target_table}: {str(e)}")
        
        logger.success("Rollback complete")
    
    def get_migration_summary(self) -> Dict[str, Any]:
        """Get summary of migration"""
        return {
            'total_tables': len(self.migration_records),
            'successful_tables': sum(1 for r in self.migration_records if r.rows_failed == 0),
            'failed_tables': sum(1 for r in self.migration_records if r.rows_failed > 0),
            'total_rows_migrated': sum(r.rows_succeeded for r in self.migration_records),
            'total_rows_failed': sum(r.rows_failed for r in self.migration_records),
            'total_rows_skipped': sum(r.rows_skipped for r in self.migration_records),
            'records': [r.to_dict() for r in self.migration_records]
        }