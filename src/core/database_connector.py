"""
Database Connector Module - FIXED
Manages connections to source and target databases
"""

from sqlalchemy import create_engine, MetaData, inspect, text
from sqlalchemy.orm import sessionmaker
from typing import List, Dict, Any, Optional
import pandas as pd

from ..utils.logger import logger
from ..utils.config import DatabaseConfig


class DatabaseConnector:
    """Handles database connections and basic operations"""
    
    def __init__(self, config: DatabaseConfig):
        self.config = config
        self.connection_string = config.get_connection_string()
        self.engine = None
        self.metadata = None
        self.inspector = None
        self.Session = None
        
    def connect(self):
        """Establish database connection"""
        try:
            self.engine = create_engine(self.connection_string, echo=False)
            self.metadata = MetaData()
            self.metadata.reflect(bind=self.engine)
            self.inspector = inspect(self.engine)
            self.Session = sessionmaker(bind=self.engine)
            logger.success(f"Connected to {self.config.type} database: {self.config.database}")
            return True
        except Exception as e:
            logger.error(f"Failed to connect to database: {str(e)}")
            raise
    
    def disconnect(self):
        """Close database connection"""
        if self.engine:
            self.engine.dispose()
            logger.info("Database connection closed")
    
    def get_tables(self) -> List[str]:
        """Get list of all tables in the database"""
        return self.inspector.get_table_names()
    
    def get_table_schema(self, table_name: str) -> List[Dict[str, Any]]:
        """Get detailed schema information for a table"""
        columns = []
        for col in self.inspector.get_columns(table_name):
            columns.append({
                'name': col['name'],
                'type': str(col['type']),
                'nullable': col['nullable'],
                'default': col.get('default'),
                'primary_key': col.get('primary_key', False)
            })
        return columns
    
    def get_primary_keys(self, table_name: str) -> List[str]:
        """Get primary key columns for a table"""
        pk = self.inspector.get_pk_constraint(table_name)
        return pk.get('constrained_columns', [])
    
    def get_foreign_keys(self, table_name: str) -> List[Dict[str, Any]]:
        """Get foreign key constraints for a table"""
        return self.inspector.get_foreign_keys(table_name)
    
    def get_unique_constraints(self, table_name: str) -> List[Dict[str, Any]]:
        """Get unique constraints for a table"""
        try:
            return self.inspector.get_unique_constraints(table_name)
        except Exception:
            return []
    
    def get_sample_data(self, table_name: str, limit: int = 100) -> pd.DataFrame:
        """Get sample data from a table"""
        query = f"SELECT * FROM {table_name} LIMIT {limit}"
        return pd.read_sql(query, self.engine)
    
    def get_row_count(self, table_name: str) -> int:
        """Get total row count for a table"""
        with self.engine.connect() as conn:
            result = conn.execute(text(f"SELECT COUNT(*) FROM {table_name}"))
            return result.scalar()
    
    def execute_query(self, query: str) -> pd.DataFrame:
        """Execute a custom SQL query"""
        return pd.read_sql(query, self.engine)
    
    def execute_statement(self, statement: str):
        """Execute a SQL statement (no return)"""
        with self.engine.connect() as conn:
            conn.execute(text(statement))
            conn.commit()
    
    def bulk_insert(self, table_name: str, data: pd.DataFrame, batch_size: int = 1000):
        """FIXED: Bulk insert with proper pandas to_sql"""
        try:
            primary_keys = self.get_primary_keys(table_name)
            unique_constraints = self.get_unique_constraints(table_name)
            
            conflict_cols = set(primary_keys)
            for uc in unique_constraints:
                conflict_cols.update(uc.get('column_names', []))
            
            inserted_count = 0
            skipped_count = 0
            
            # CRITICAL FIX: Use pandas to_sql with proper method
            with self.engine.begin() as conn:
                if self.config.type == "sqlite" and conflict_cols:
                    # For SQLite with conflict handling, insert row by row
                    for idx, row in data.iterrows():
                        try:
                            row_df = pd.DataFrame([row])
                            row_df.to_sql(
                                table_name, 
                                conn, 
                                if_exists='append', 
                                index=False,
                                method='multi'
                            )
                            inserted_count += 1
                        except Exception:
                            skipped_count += 1
                else:
                    # Standard batch insert using pandas
                    data.to_sql(
                        table_name, 
                        conn, 
                        if_exists='append', 
                        index=False,
                        chunksize=batch_size,
                        method='multi'
                    )
                    inserted_count = len(data)
            
            logger.success(f"Inserted {inserted_count} rows into {table_name}")
            if skipped_count > 0:
                logger.info(f"  Skipped {skipped_count} duplicate rows")
            return inserted_count, skipped_count
            
        except Exception as e:
            logger.error(f"Failed to insert data into {table_name}: {str(e)}")
            raise
    
    def truncate_table(self, table_name: str):
        """Truncate a table"""
        try:
            with self.engine.connect() as conn:
                if self.config.type == "sqlite":
                    conn.execute(text(f"DELETE FROM {table_name}"))
                else:
                    conn.execute(text(f"TRUNCATE TABLE {table_name}"))
                conn.commit()
            logger.info(f"Truncated table {table_name}")
        except Exception as e:
            logger.error(f"Failed to truncate {table_name}: {str(e)}")
            raise
    
    def table_exists(self, table_name: str) -> bool:
        """Check if a table exists"""
        return table_name in self.get_tables()
    
    def get_column_stats(self, table_name: str, column_name: str) -> Dict[str, Any]:
        """Get statistical information about a column"""
        query = f"""
        SELECT 
            COUNT(*) as total_count,
            COUNT({column_name}) as non_null_count,
            COUNT(DISTINCT {column_name}) as distinct_count
        FROM {table_name}
        """
        
        df = self.execute_query(query)
        total = df['total_count'].iloc[0]
        non_null = df['non_null_count'].iloc[0]
        distinct = df['distinct_count'].iloc[0]
        
        return {
            'total_count': total,
            'non_null_count': non_null,
            'null_count': total - non_null,
            'null_percentage': ((total - non_null) / total * 100) if total > 0 else 0,
            'distinct_count': distinct,
            'cardinality': (distinct / non_null * 100) if non_null > 0 else 0
        }


class DatabaseManager:
    """Manages both source and target database connections"""
    
    def __init__(self, source_config: DatabaseConfig, target_config: DatabaseConfig):
        self.source = DatabaseConnector(source_config)
        self.target = DatabaseConnector(target_config)
    
    def connect_all(self):
        """Connect to both databases"""
        logger.subsection("Connecting to Databases")
        self.source.connect()
        self.target.connect()
        logger.success("All database connections established")
    
    def disconnect_all(self):
        """Disconnect from both databases"""
        self.source.disconnect()
        self.target.disconnect()
        logger.info("All database connections closed")
    
    def __enter__(self):
        """Context manager entry"""
        self.connect_all()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.disconnect_all()