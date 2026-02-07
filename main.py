#!/usr/bin/env python3
"""
AI-Powered Intelligent Data Migration System
Main Execution Script

This is the primary entry point that orchestrates the complete migration pipeline.
"""

import sys
import json
from pathlib import Path
import webbrowser
import os

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.utils.config import config
from src.utils.logger import set_logger, logger
from src.core.database_connector import DatabaseManager
from src.core.schema_discovery import SchemaDiscovery
from src.core.ai_mapper import AIMapper
from src.core.transformation_engine import TransformationEngine
from src.core.migration_executor import MigrationExecutor
from src.core.validation_engine import ValidationEngine
from src.explainability.explainer import Explainer
from src.visualization.mapping_visualizer import MappingVisualizer
from src.innovation.risk_scorer import RiskScorer
from src.innovation.anomaly_detector import AnomalyDetector, SelfHealingEngine, HumanInLoopSimulator
import random, numpy as np, torch, os
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
os.environ['PYTHONHASHSEED'] = str(SEED)

def create_sample_databases():
    """Create sample source and target databases"""
    logger.section("Creating Sample Databases")
    
    # Create source database
    from data.source_db.create_source import create_source_database
    create_source_database(config.source_db.database)
    
    # Create target database
    from data.target_db.create_target import create_target_database
    create_target_database(config.target_db.database)
    
    logger.success("Sample databases created successfully")


def main():
    """Main execution flow"""
    
    # Setup
    config.create_output_directories()
    set_logger(log_file=config.log_file, level=config.log_level)
    
    logger.info("╔" + "═" * 78 + "╗")
    logger.info("║" + " " * 10 + "AI-POWERED INTELLIGENT DATA MIGRATION SYSTEM" + " " * 24 + "║")
    logger.info("╚" + "═" * 78 + "╝")
    logger.info("")
    
    try:
        # Step 1: Create sample databases
        create_sample_databases()
        
        # Step 2: Connect to databases
        with DatabaseManager(config.source_db, config.target_db) as db_manager:
            
            # Step 3: Discover and profile schemas
            logger.section("Schema Discovery & Profiling")
            
            source_discovery = SchemaDiscovery(db_manager.source)
            source_schema = source_discovery.discover_schema()
            
            target_discovery = SchemaDiscovery(db_manager.target)
            target_schema = target_discovery.discover_schema()
            
            # Step 4: AI-Powered Mapping
            logger.section("AI-Powered Column Mapping")
            
            mapper = AIMapper(config.mapping)
            mapping_result = mapper.generate_mappings(source_schema, target_schema)
            
            # Save mapping result
            with open(config.mapping_report_path, 'w',encoding="utf-8") as f:
                json.dump(mapping_result.to_dict(), f, indent=2)
            logger.info(f"Mapping report saved: {config.mapping_report_path}")
            
            # Step 5: Risk Assessment (INNOVATION)
            if config.enable_risk_scoring:
                logger.section("Risk Assessment (INNOVATION)")
                
                risk_scorer = RiskScorer()
                risk_assessments = []
                
                for mapping in mapping_result.mappings:
                    # Find column profiles
                    source_table = next(t for t in source_schema.tables if t.name == mapping.source_table)
                    source_col = next(c for c in source_table.columns if c.name == mapping.source_column)
                    
                    target_table = next(t for t in target_schema.tables if t.name == mapping.target_table)
                    target_col = next(c for c in target_table.columns if c.name == mapping.target_column)
                    
                    assessment = risk_scorer.assess_risk(
                        mapping.to_dict(),
                        source_col.to_dict(),
                        target_col.to_dict()
                    )
                    risk_assessments.append(assessment)
                
                risk_report = risk_scorer.generate_risk_report(risk_assessments)
                
                # Save risk report
                with open(config.output_dir + '/risk_report.json', 'w',encoding="utf-8") as f:
                    json.dump(risk_report, f, indent=2)
            
            # Step 6: Human-in-the-Loop Simulation (INNOVATION)
            if config.enable_human_in_loop:
                logger.section("Human-in-the-Loop Approval (INNOVATION)")
                
                hitl = HumanInLoopSimulator()
                approval_result = hitl.simulate_approval_workflow(
                    [m.to_dict() for m in mapping_result.mappings]
                )
                
                logger.info(f"Approval rate: {approval_result['approval_rate']:.1f}%")
                logger.info(f"Auto-approved: {approval_result['auto_approved_count']}")
                logger.info(f"Need review: {approval_result['needs_review_count']}")
                logger.info(f"Rejected: {approval_result['rejected_count']}")
            
            # Step 7: Transformation & Migration
            logger.section("Data Transformation & Migration")
            
            transformer = TransformationEngine(config.transformation)
            executor = MigrationExecutor(
                db_manager.source,
                db_manager.target,
                transformer,
                config.transformation
            )
            
            migration_result = executor.execute_migration(
                [m.to_dict() for m in mapping_result.mappings],
                dry_run=config.dry_run
            )
            
            # Save migration result
            with open(config.output_dir + '/migration_result.json', 'w',encoding="utf-8") as f:
                json.dump(migration_result.to_dict(), f, indent=2)
            
            # Step 8: Validation
            logger.section("Data Quality Validation")
            
            validator = ValidationEngine(
                db_manager.source,
                db_manager.target,
                config.validation
            )
            
            validation_report = validator.validate_migration(
                [m.to_dict() for m in mapping_result.mappings]
            )
            
            # Save validation report
            with open(config.validation_report_path, 'w',encoding="utf-8") as f:
                json.dump(validation_report.to_dict(), f, indent=2)
            logger.info(f"Validation report saved: {config.validation_report_path}")
            
            # Step 9: Anomaly Detection (INNOVATION)
            if config.enable_anomaly_detection:
                logger.section("Anomaly Detection (INNOVATION)")
                
                detector = AnomalyDetector()
                
                # Get sample data for anomaly detection
                source_table = source_schema.tables[0].name
                target_table = target_schema.tables[0].name
                
                source_data = db_manager.source.get_sample_data(source_table, limit=1000)
                target_data = db_manager.target.get_sample_data(target_table, limit=1000)
                
                anomaly_report = detector.generate_anomaly_report(
                    source_data,
                    target_data,
                    [m.to_dict() for m in mapping_result.mappings]
                )
                
                # Save anomaly report
                with open(config.output_dir + '/anomaly_report.json', 'w',encoding="utf-8") as f:
                    json.dump(anomaly_report, f, indent=2)
            
            # Step 10: Self-Healing Suggestions (INNOVATION)
            if config.enable_self_healing:
                logger.section("Self-Healing Suggestions (INNOVATION)")
                
                healer = SelfHealingEngine()
                
                # Simulate some failed mappings for demonstration
                failed_mappings = [
                    m.to_dict() for m in mapping_result.mappings[:2]
                ]
                for fm in failed_mappings:
                    fm['failure_reason'] = 'Type conversion error'
                
                healing_report = healer.generate_healing_report(failed_mappings)
                
                # Save healing report
                with open(config.output_dir + '/healing_report.json', 'w',encoding="utf-8") as f:
                    json.dump(healing_report, f, indent=2)
            
            # Step 11: Generate Explanations
            logger.section("Generating Explanations")
            
            explainer = Explainer()
            
            # Generate detailed explanations
            full_explanation = explainer.explain_all_mappings(
                [m.to_dict() for m in mapping_result.mappings]
            )
            
            with open(config.explanation_path, 'w',encoding="utf-8") as f:
                f.write(full_explanation)
            logger.info(f"Explanations saved: {config.explanation_path}")
            
            # Generate stakeholder summary
            stakeholder_summary = explainer.generate_stakeholder_summary(
                [m.to_dict() for m in mapping_result.mappings],
                validation_report.to_dict()
            )
            
            with open(config.output_dir + '/stakeholder_summary.txt', 'w',encoding="utf-8") as f:
                f.write(stakeholder_summary)
            
            # Step 12: Generate Visualization
            logger.section("Generating Visualization Dashboard")
            
            visualizer = MappingVisualizer()
            visualizer.create_dashboard(
                [m.to_dict() for m in mapping_result.mappings],
                mapping_result.unmapped_source_columns,
                mapping_result.unmapped_target_columns,
                validation_report.to_dict(),
                config.dashboard_path
            )
            
            logger.info(f"Dashboard saved: {config.dashboard_path}")
        
        # Final Summary
        logger.section("Migration Complete - Summary")
        logger.success("✓ Schema Discovery & Profiling")
        logger.success("✓ AI-Powered Mapping")
        logger.success("✓ Risk Assessment")
        logger.success("✓ Data Transformation")
        logger.success("✓ Migration Execution")
        logger.success("✓ Validation")
        logger.success("✓ Anomaly Detection")
        logger.success("✓ Explainability")
        logger.success("✓ Visualization")
        
        logger.info("")
        logger.info("📊 Generated Outputs:")
        logger.info(f"  • Dashboard: {config.dashboard_path}")
        logger.info(f"  • Mapping Report: {config.mapping_report_path}")
        logger.info(f"  • Validation Report: {config.validation_report_path}")
        logger.info(f"  • Explanations: {config.explanation_path}")
        logger.info(f"  • Stakeholder Summary: {config.output_dir}/stakeholder_summary.txt")
        
        if config.enable_risk_scoring:
            logger.info(f"  • Risk Report: {config.output_dir}/risk_report.json")
        if config.enable_anomaly_detection:
            logger.info(f"  • Anomaly Report: {config.output_dir}/anomaly_report.json")
        if config.enable_self_healing:
            logger.info(f"  • Healing Suggestions: {config.output_dir}/healing_report.json")
        
        logger.info("")
        logger.info("🎯 Next Steps:")
        logger.info("  1. Open the dashboard in a web browser")
        logger.info(f"     file://{Path(config.dashboard_path).absolute()}")
        logger.info("  2. Review mapping explanations")
        logger.info("  3. Check validation results")
        logger.info("  4. Verify migrated data in target database")
        
        return 0
        
    except Exception as e:
        logger.error(f"Migration failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1
if __name__ == "__main__":
    dashboard_path = os.path.abspath("outputs/migration_dashboard.html")
    webbrowser.open(f"file://{dashboard_path}")
    sys.exit(main())
