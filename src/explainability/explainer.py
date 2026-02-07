"""
Explainability Module
Generates human-readable explanations for mapping decisions
"""

from typing import Dict, List, Any
from ..utils.logger import logger


class Explainer:
    """Generates explanations for AI mapping decisions"""
    
    def __init__(self):
        pass
    
    def explain_mapping(self, mapping: Dict) -> str:
        """Generate detailed explanation for a single mapping"""
        
        explanation = []
        
        # Header
        explanation.append("=" * 80)
        explanation.append(f"COLUMN MAPPING EXPLANATION")
        explanation.append("=" * 80)
        explanation.append("")
        
        # Basic info
        explanation.append(f"Mapping: {mapping['source_table']}.{mapping['source_column']} → "
                          f"{mapping['target_table']}.{mapping['target_column']}")
        explanation.append(f"Confidence: {mapping['confidence']:.2f} ({self._confidence_level(mapping['confidence'])})")
        explanation.append(f"Mapping Type: {mapping['mapping_type']}")
        explanation.append(f"Risk Level: {mapping['risk_level'].upper()}")
        explanation.append("")
        
        # Reasoning
        explanation.append("REASONING:")
        explanation.append("-" * 80)
        
        reasoning = mapping.get('reasoning', {})
        
        # Semantic similarity
        sem_sim = reasoning.get('semantic_similarity', 0)
        explanation.append(f"• Semantic Similarity: {sem_sim:.2f}")
        if sem_sim > 0.8:
            explanation.append(f"  ✓ Strong semantic match - column names clearly indicate similar concepts")
        elif sem_sim > 0.5:
            explanation.append(f"  ~ Moderate semantic match - column names suggest related concepts")
        else:
            explanation.append(f"  ⚠ Weak semantic match - column names may represent different concepts")
        explanation.append("")
        
        # Pattern similarity
        pat_sim = reasoning.get('pattern_similarity', 0)
        explanation.append(f"• Data Pattern Similarity: {pat_sim:.2f}")
        if pat_sim > 0.8:
            explanation.append(f"  ✓ Data patterns strongly match - similar value formats detected")
        elif pat_sim > 0.5:
            explanation.append(f"  ~ Data patterns moderately match - some format similarities")
        else:
            explanation.append(f"  ⚠ Data patterns differ - value formats may need transformation")
        explanation.append("")
        
        # Context similarity
        ctx_sim = reasoning.get('context_similarity', 0)
        explanation.append(f"• Context Similarity: {ctx_sim:.2f}")
        if ctx_sim > 0.8:
            explanation.append(f"  ✓ Strong context match - data types and constraints align well")
        elif ctx_sim > 0.5:
            explanation.append(f"  ~ Moderate context match - some type/constraint differences")
        else:
            explanation.append(f"  ⚠ Context mismatch - significant type or constraint differences")
        explanation.append("")
        
        # Overall assessment
        explanation.append("ASSESSMENT:")
        explanation.append("-" * 80)
        confidence = mapping['confidence']
        
        if confidence >= 0.8:
            explanation.append("✓ HIGH CONFIDENCE - This mapping is highly reliable and can be auto-approved.")
            explanation.append("  The semantic meaning, data patterns, and context all strongly indicate")
            explanation.append("  that these columns represent the same business entity.")
        elif confidence >= 0.5:
            explanation.append("~ MEDIUM CONFIDENCE - This mapping is reasonable but should be reviewed.")
            explanation.append("  While there are similarities between the columns, some differences")
            explanation.append("  exist that warrant human verification before migration.")
        else:
            explanation.append("⚠ LOW CONFIDENCE - This mapping requires careful human review.")
            explanation.append("  The system found this as the best available match, but significant")
            explanation.append("  differences exist that make automatic migration risky.")
        explanation.append("")
        
        # Transformation requirements
        if mapping.get('requires_transformation'):
            explanation.append("TRANSFORMATION REQUIRED:")
            explanation.append("-" * 80)
            transform_type = mapping.get('transformation_type', 'unknown')
            explanation.append(f"Type: {transform_type}")
            explanation.append(f"Reason: Data formats or types differ between source and target columns")
            explanation.append(f"Action: Automatic transformation will be applied during migration")
            explanation.append("")
        else:
            explanation.append("TRANSFORMATION: Not required - direct mapping possible")
            explanation.append("")
        
        # Risk assessment
        explanation.append("RISK ANALYSIS:")
        explanation.append("-" * 80)
        risk = mapping['risk_level']
        
        if risk == 'low':
            explanation.append("✓ LOW RISK - Safe to proceed with this mapping")
            explanation.append("  • High confidence score")
            explanation.append("  • No critical data type mismatches")
            explanation.append("  • Not a primary or foreign key column")
        elif risk == 'medium':
            explanation.append("~ MEDIUM RISK - Proceed with caution")
            explanation.append("  • Moderate confidence score, or")
            explanation.append("  • Key column involved, or")
            explanation.append("  • Some data type differences")
        else:
            explanation.append("⚠ HIGH RISK - Requires careful review")
            explanation.append("  • Low confidence score, or")
            explanation.append("  • Critical column (PK/FK) with uncertainties, or")
            explanation.append("  • Significant data type or pattern mismatches")
        explanation.append("")
        
        # Alternative mappings
        alternatives = mapping.get('alternatives', [])
        if alternatives:
            explanation.append("ALTERNATIVE MAPPINGS CONSIDERED:")
            explanation.append("-" * 80)
            for i, alt in enumerate(alternatives, 1):
                explanation.append(f"{i}. {alt['column']}")
                explanation.append(f"   Confidence: {alt['confidence']:.2f}")
                explanation.append(f"   Reason for rejection: {alt['reason']}")
                explanation.append("")
        
        # Recommendations
        explanation.append("RECOMMENDATIONS:")
        explanation.append("-" * 80)
        
        if confidence >= 0.8 and risk == 'low':
            explanation.append("✓ APPROVE - This mapping can be automatically approved and migrated")
        elif confidence >= 0.5:
            explanation.append("~ REVIEW - Recommend manual review before migration")
            explanation.append("  • Verify that business logic aligns with this mapping")
            explanation.append("  • Check sample data to confirm semantic correctness")
        else:
            explanation.append("⚠ REJECT OR REVISE - This mapping should not be used without revision")
            explanation.append("  • Manual mapping may be required")
            explanation.append("  • Consider if this column should be migrated at all")
        
        explanation.append("")
        explanation.append("=" * 80)
        explanation.append("")
        
        return "\n".join(explanation)
    
    def explain_all_mappings(self, mappings: List[Dict]) -> str:
        """Generate explanations for all mappings"""
        logger.subsection("Generating Mapping Explanations")
        
        explanations = []
        
        # Summary header
        explanations.append("╔" + "═" * 78 + "╗")
        explanations.append("║" + " " * 15 + "AI-POWERED DATA MIGRATION SYSTEM" + " " * 31 + "║")
        explanations.append("║" + " " * 20 + "MAPPING EXPLANATIONS REPORT" + " " * 31 + "║")
        explanations.append("╚" + "═" * 78 + "╝")
        explanations.append("")
        
        # Executive summary
        explanations.append("EXECUTIVE SUMMARY")
        explanations.append("=" * 80)
        
        high_conf = sum(1 for m in mappings if m['confidence'] >= 0.8)
        med_conf = sum(1 for m in mappings if 0.5 <= m['confidence'] < 0.8)
        low_conf = sum(1 for m in mappings if m['confidence'] < 0.5)
        
        explanations.append(f"Total Mappings: {len(mappings)}")
        explanations.append(f"  • High Confidence (≥0.8): {high_conf} ({high_conf/len(mappings)*100:.1f}%)")
        explanations.append(f"  • Medium Confidence (0.5-0.8): {med_conf} ({med_conf/len(mappings)*100:.1f}%)")
        explanations.append(f"  • Low Confidence (<0.5): {low_conf} ({low_conf/len(mappings)*100:.1f}%)")
        explanations.append("")
        
        low_risk = sum(1 for m in mappings if m['risk_level'] == 'low')
        med_risk = sum(1 for m in mappings if m['risk_level'] == 'medium')
        high_risk = sum(1 for m in mappings if m['risk_level'] == 'high')
        
        explanations.append("Risk Distribution:")
        explanations.append(f"  • Low Risk: {low_risk}")
        explanations.append(f"  • Medium Risk: {med_risk}")
        explanations.append(f"  • High Risk: {high_risk}")
        explanations.append("")
        explanations.append("")
        
        # Individual mapping explanations
        for i, mapping in enumerate(mappings, 1):
            explanations.append(f"\nMAPPING {i} of {len(mappings)}")
            explanations.append(self.explain_mapping(mapping))
        
        full_explanation = "\n".join(explanations)
        
        logger.success(f"Generated explanations for {len(mappings)} mappings")
        
        return full_explanation
    
    def _confidence_level(self, confidence: float) -> str:
        """Convert confidence score to text level"""
        if confidence >= 0.8:
            return "High"
        elif confidence >= 0.5:
            return "Medium"
        else:
            return "Low"
    
    def generate_stakeholder_summary(self, mappings: List[Dict], 
                                    validation_report: Dict) -> str:
        """Generate executive summary for non-technical stakeholders"""
        
        summary = []
        
        summary.append("╔" + "═" * 78 + "╗")
        summary.append("║" + " " * 10 + "DATA MIGRATION - EXECUTIVE SUMMARY" + " " * 34 + "║")
        summary.append("╚" + "═" * 78 + "╝")
        summary.append("")
        
        # Migration readiness
        high_conf = sum(1 for m in mappings if m['confidence'] >= 0.8)
        ready_pct = (high_conf / len(mappings) * 100) if mappings else 0
        
        summary.append("MIGRATION READINESS")
        summary.append("=" * 80)
        
        if ready_pct >= 80:
            summary.append("✓ READY FOR MIGRATION")
            summary.append(f"  {ready_pct:.0f}% of mappings are high-confidence and ready to proceed")
        elif ready_pct >= 50:
            summary.append("~ MOSTLY READY - REVIEW RECOMMENDED")
            summary.append(f"  {ready_pct:.0f}% of mappings are high-confidence")
            summary.append(f"  {100-ready_pct:.0f}% require review before migration")
        else:
            summary.append("⚠ NOT READY - SIGNIFICANT REVIEW REQUIRED")
            summary.append(f"  Only {ready_pct:.0f}% of mappings are high-confidence")
            summary.append(f"  Manual intervention needed for {100-ready_pct:.0f}% of mappings")
        
        summary.append("")
        
        # Key risks
        high_risk = [m for m in mappings if m['risk_level'] == 'high']
        
        if high_risk:
            summary.append("KEY RISKS IDENTIFIED")
            summary.append("=" * 80)
            for m in high_risk[:5]:  # Show top 5
                summary.append(f"• {m['source_column']} → {m['target_column']}")
                summary.append(f"  Confidence: {m['confidence']:.2f} | Risk: {m['risk_level']}")
            if len(high_risk) > 5:
                summary.append(f"  ... and {len(high_risk)-5} more high-risk mappings")
            summary.append("")
        
        # Validation status
        summary.append("DATA QUALITY VALIDATION")
        summary.append("=" * 80)
        val_status = validation_report.get('overall_status', 'unknown')
        
        if val_status == 'passed':
            summary.append("✓ ALL CHECKS PASSED")
        elif val_status == 'warning':
            summary.append("~ WARNINGS DETECTED")
        else:
            summary.append("⚠ CRITICAL ISSUES FOUND")
        
        summary.append(f"  Total checks: {validation_report.get('total_checks', 0)}")
        summary.append(f"  Passed: {validation_report.get('passed_checks', 0)}")
        summary.append(f"  Failed: {validation_report.get('failed_checks', 0)}")
        summary.append("")
        
        # Recommendations
        summary.append("RECOMMENDATIONS")
        summary.append("=" * 80)
        
        if ready_pct >= 80 and val_status == 'passed':
            summary.append("✓ Proceed with migration")
            summary.append("  • All critical checks passed")
            summary.append("  • High confidence in mappings")
            summary.append("  • Low risk overall")
        else:
            summary.append("~ Review required before proceeding:")
            if ready_pct < 80:
                summary.append("  • Review low-confidence mappings")
            if high_risk:
                summary.append(f"  • Address {len(high_risk)} high-risk mappings")
            if val_status != 'passed':
                summary.append("  • Resolve validation issues")
        
        summary.append("")
        summary.append("=" * 80)
        
        return "\n".join(summary)
