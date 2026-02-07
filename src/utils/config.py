"""
Configuration Management Module
Centralizes all system configuration settings
"""

import os
from dataclasses import dataclass
from typing import Dict, List


@dataclass
class DatabaseConfig:
    """Database connection configuration"""
    type: str  # sqlite, postgresql, mysql
    host: str = "localhost"
    port: int = 5432
    database: str = ""
    username: str = ""
    password: str = ""
    
    def get_connection_string(self) -> str:
        """Generate SQLAlchemy connection string"""
        if self.type == "sqlite":
            return f"sqlite:///{self.database}"
        elif self.type == "postgresql":
            return f"postgresql://{self.username}:{self.password}@{self.host}:{self.port}/{self.database}"
        else:
            raise ValueError(f"Unsupported database type: {self.type}")


@dataclass
class MappingConfig:
    """AI mapping configuration"""
    confidence_threshold_high: float = 0.8
    confidence_threshold_medium: float = 0.5
    semantic_similarity_weight: float = 0.4
    data_pattern_weight: float = 0.35
    context_weight: float = 0.25
    max_alternatives: int = 3
    use_llm_explanations: bool = True


@dataclass
class TransformationConfig:
    """Transformation engine configuration"""
    batch_size: int = 1000
    enable_type_conversion: bool = True
    enable_field_splitting: bool = True
    enable_value_standardization: bool = True
    date_format: str = "%Y-%m-%d"
    

@dataclass
class ValidationConfig:
    """Validation configuration"""
    row_count_tolerance: float = 0.01  # 1% tolerance
    null_drift_threshold: float = 0.05  # 5% threshold
    enable_referential_integrity: bool = True
    enable_duplicate_detection: bool = True
    enable_pattern_validation: bool = True


@dataclass
class VisualizationConfig:
    """Visualization configuration"""
    output_format: str = "html"  # html, png, svg
    graph_layout: str = "hierarchical"  # hierarchical, force, circular
    color_scheme: Dict[str, str] = None
    
    def __post_init__(self):
        if self.color_scheme is None:
            self.color_scheme = {
                "high_confidence": "#28a745",
                "medium_confidence": "#ffc107", 
                "low_confidence": "#dc3545",
                "unmapped": "#6c757d"
            }


class Config:
    """Main configuration class"""
    
    def __init__(self):
        # Database configurations
        self.source_db = DatabaseConfig(
            type="sqlite",
            database="data/source_db/legacy_system.db"
        )
        
        self.target_db = DatabaseConfig(
            type="sqlite",
            database="data/target_db/modern_system.db"
        )
        
        # Feature configurations
        self.mapping = MappingConfig()
        self.transformation = TransformationConfig()
        self.validation = ValidationConfig()
        self.visualization = VisualizationConfig()
        
        # Output paths
        self.output_dir = "outputs"
        self.mapping_report_path = os.path.join(self.output_dir, "mapping_report.json")
        self.validation_report_path = os.path.join(self.output_dir, "validation_report.json")
        self.explanation_path = os.path.join(self.output_dir, "explanations.txt")
        self.dashboard_path = os.path.join(self.output_dir, "migration_dashboard.html")
        
        # Innovation features
        self.enable_risk_scoring = True
        self.enable_anomaly_detection = True
        self.enable_self_healing = True
        self.enable_human_in_loop = True
        
        # Logging
        self.log_level = "INFO"
        self.log_file = os.path.join(self.output_dir, "migration.log")
        
        # Dry run mode
        self.dry_run = False
        
    def create_output_directories(self):
        """Create output directories if they don't exist"""
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self.source_db.database), exist_ok=True)
        os.makedirs(os.path.dirname(self.target_db.database), exist_ok=True)


# Global configuration instance
config = Config()
