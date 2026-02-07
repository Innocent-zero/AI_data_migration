"""
Visualization Module
Creates interactive visualizations of migration mappings
"""

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import networkx as nx
from typing import Dict, List
import json

from ..utils.logger import logger


class MappingVisualizer:
    """Creates visual representations of mappings"""
    
    def __init__(self):
        self.colors = {
            'high': '#28a745',     # Green
            'medium': '#ffc107',   # Yellow
            'low': '#dc3545',      # Red
            'unmapped': '#6c757d'  # Gray
        }
    
    def create_dashboard(self, mappings: List[Dict], unmapped_source: List[Dict],
                        unmapped_target: List[Dict], validation_report: Dict,
                        output_path: str):
        """Create complete interactive dashboard"""
        logger.subsection("Generating Interactive Dashboard")
        
        # Create HTML dashboard with multiple visualizations
        html_parts = []
        
        # Header
        html_parts.append(self._create_header())
        
        # Summary statistics
        html_parts.append(self._create_summary_section(mappings, validation_report))
        
        # Mapping graph
        mapping_graph = self._create_mapping_graph(mappings, unmapped_source, unmapped_target)
        html_parts.append(f'<div class="visualization">{mapping_graph.to_html(include_plotlyjs="cdn", div_id="mapping_graph")}</div>')
        
        # Confidence distribution
        conf_chart = self._create_confidence_chart(mappings)
        html_parts.append(f'<div class="visualization">{conf_chart.to_html(include_plotlyjs=False, div_id="confidence_chart")}</div>')
        
        # Risk distribution
        risk_chart = self._create_risk_chart(mappings)
        html_parts.append(f'<div class="visualization">{risk_chart.to_html(include_plotlyjs=False, div_id="risk_chart")}</div>')
        
        # Mapping table
        html_parts.append(self._create_mapping_table(mappings))
        
        # Footer
        html_parts.append(self._create_footer())
        
        # Combine all parts
        full_html = "\n".join(html_parts)
        
        # Write to file
        with open(output_path, 'w',encoding="utf-8") as f:
            f.write(full_html)
        
        logger.success(f"Dashboard created: {output_path}")
    
    def _create_header(self) -> str:
        """Create HTML header with CSS"""
        return """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI-Powered Data Migration Dashboard</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: #333;
            padding: 20px;
        }
        
        .container {
            max-width: 1400px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            overflow: hidden;
        }
        
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px;
            text-align: center;
        }
        
        .header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
            font-weight: 700;
        }
        
        .header p {
            font-size: 1.2em;
            opacity: 0.9;
        }
        
        .summary {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            padding: 40px;
            background: #f8f9fa;
        }
        
        .stat-card {
            background: white;
            padding: 30px;
            border-radius: 15px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            transition: transform 0.3s ease;
        }
        
        .stat-card:hover {
            transform: translateY(-5px);
        }
        
        .stat-value {
            font-size: 3em;
            font-weight: 700;
            margin: 10px 0;
        }
        
        .stat-label {
            color: #666;
            font-size: 0.9em;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        
        .stat-card.high { border-left: 5px solid #28a745; }
        .stat-card.medium { border-left: 5px solid #ffc107; }
        .stat-card.low { border-left: 5px solid #dc3545; }
        .stat-card.info { border-left: 5px solid #17a2b8; }
        
        .visualization {
            padding: 40px;
            border-bottom: 1px solid #eee;
        }
        
        .section-title {
            font-size: 1.8em;
            margin-bottom: 20px;
            color: #333;
            font-weight: 600;
        }
        
        table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 20px;
        }
        
        th, td {
            padding: 15px;
            text-align: left;
            border-bottom: 1px solid #eee;
        }
        
        th {
            background: #f8f9fa;
            font-weight: 600;
            color: #666;
            text-transform: uppercase;
            font-size: 0.85em;
            letter-spacing: 1px;
        }
        
        tr:hover {
            background: #f8f9fa;
        }
        
        .confidence-badge {
            padding: 5px 15px;
            border-radius: 20px;
            font-size: 0.85em;
            font-weight: 600;
            display: inline-block;
        }
        
        .confidence-high { background: #d4edda; color: #155724; }
        .confidence-medium { background: #fff3cd; color: #856404; }
        .confidence-low { background: #f8d7da; color: #721c24; }
        
        .footer {
            padding: 30px;
            text-align: center;
            background: #f8f9fa;
            color: #666;
            font-size: 0.9em;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🚀 AI-Powered Data Migration Dashboard</h1>
            <p>Intelligent Mapping • Full Explainability • Comprehensive Validation</p>
        </div>
"""
    
    def _create_summary_section(self, mappings: List[Dict], validation_report: Dict) -> str:
        """Create summary statistics section"""
        high_conf = sum(1 for m in mappings if m['confidence'] >= 0.8)
        med_conf = sum(1 for m in mappings if 0.5 <= m['confidence'] < 0.8)
        low_conf = sum(1 for m in mappings if m['confidence'] < 0.5)
        
        validation_status = validation_report.get('overall_status', 'unknown')
        passed_checks = validation_report.get('passed_checks', 0)
        total_checks = validation_report.get('total_checks', 0)
        
        return f"""
        <div class="summary">
            <div class="stat-card info">
                <div class="stat-label">Total Mappings</div>
                <div class="stat-value">{len(mappings)}</div>
            </div>
            <div class="stat-card high">
                <div class="stat-label">High Confidence</div>
                <div class="stat-value">{high_conf}</div>
                <div class="stat-label">{high_conf/len(mappings)*100:.0f}%</div>
            </div>
            <div class="stat-card medium">
                <div class="stat-label">Medium Confidence</div>
                <div class="stat-value">{med_conf}</div>
                <div class="stat-label">{med_conf/len(mappings)*100:.0f}%</div>
            </div>
            <div class="stat-card low">
                <div class="stat-label">Low Confidence</div>
                <div class="stat-value">{low_conf}</div>
                <div class="stat-label">{low_conf/len(mappings)*100:.0f}%</div>
            </div>
            <div class="stat-card {'high' if validation_status == 'passed' else 'medium' if validation_status == 'warning' else 'low'}">
                <div class="stat-label">Validation Status</div>
                <div class="stat-value" style="font-size: 1.5em;">{validation_status.upper()}</div>
                <div class="stat-label">{passed_checks}/{total_checks} Checks Passed</div>
            </div>
        </div>
"""
    
    def _create_mapping_graph(self, mappings: List[Dict], unmapped_source: List[Dict],
                             unmapped_target: List[Dict]) -> go.Figure:
        """Create Sankey diagram of mappings"""
        
        # Build node lists
        source_nodes = list(set([f"{m['source_table']}.{m['source_column']}" for m in mappings]))
        target_nodes = list(set([f"{m['target_table']}.{m['target_column']}" for m in mappings]))
        
        # Add unmapped
        source_nodes.extend([f"{u['table']}.{u['column']}" for u in unmapped_source])
        target_nodes.extend([f"{u['table']}.{u['column']}" for u in unmapped_target])
        
        all_nodes = source_nodes + target_nodes
        node_indices = {node: i for i, node in enumerate(all_nodes)}
        
        # Build links
        source_indices = []
        target_indices = []
        values = []
        colors = []
        
        for m in mappings:
            src = f"{m['source_table']}.{m['source_column']}"
            tgt = f"{m['target_table']}.{m['target_column']}"
            
            source_indices.append(node_indices[src])
            target_indices.append(node_indices[tgt])
            values.append(m['confidence'])
            
            # Color based on confidence
            if m['confidence'] >= 0.8:
                colors.append('rgba(40, 167, 69, 0.4)')
            elif m['confidence'] >= 0.5:
                colors.append('rgba(255, 193, 7, 0.4)')
            else:
                colors.append('rgba(220, 53, 69, 0.4)')
        
        fig = go.Figure(data=[go.Sankey(
            node=dict(
                pad=15,
                thickness=20,
                line=dict(color="black", width=0.5),
                label=all_nodes,
                color="lightblue"
            ),
            link=dict(
                source=source_indices,
                target=target_indices,
                value=values,
                color=colors
            )
        )])
        
        fig.update_layout(
            title="Column Mapping Flow (Source → Target)",
            font=dict(size=12),
            height=600
        )
        
        return fig
    
    def _create_confidence_chart(self, mappings: List[Dict]) -> go.Figure:
        """Create confidence distribution chart"""
        
        confidences = [m['confidence'] for m in mappings]
        
        fig = go.Figure()
        
        fig.add_trace(go.Histogram(
            x=confidences,
            nbinsx=20,
            marker_color='rgb(102, 126, 234)',
            opacity=0.7
        ))
        
        fig.update_layout(
            title="Mapping Confidence Distribution",
            xaxis_title="Confidence Score",
            yaxis_title="Number of Mappings",
            height=400,
            showlegend=False
        )
        
        return fig
    
    def _create_risk_chart(self, mappings: List[Dict]) -> go.Figure:
        """Create risk distribution pie chart"""
        
        risk_counts = {
            'Low': sum(1 for m in mappings if m['risk_level'] == 'low'),
            'Medium': sum(1 for m in mappings if m['risk_level'] == 'medium'),
            'High': sum(1 for m in mappings if m['risk_level'] == 'high')
        }
        
        fig = go.Figure(data=[go.Pie(
            labels=list(risk_counts.keys()),
            values=list(risk_counts.values()),
            marker=dict(colors=['#28a745', '#ffc107', '#dc3545']),
            hole=0.4
        )])
        
        fig.update_layout(
            title="Risk Level Distribution",
            height=400
        )
        
        return fig
    
    def _create_mapping_table(self, mappings: List[Dict]) -> str:
        """Create detailed mapping table"""
        
        rows = []
        for m in mappings:
            conf_class = 'high' if m['confidence'] >= 0.8 else 'medium' if m['confidence'] >= 0.5 else 'low'
            
            rows.append(f"""
                <tr>
                    <td>{m['source_table']}.{m['source_column']}</td>
                    <td>→</td>
                    <td>{m['target_table']}.{m['target_column']}</td>
                    <td><span class="confidence-badge confidence-{conf_class}">{m['confidence']:.2f}</span></td>
                    <td>{m['risk_level'].upper()}</td>
                    <td>{'Yes' if m['requires_transformation'] else 'No'}</td>
                </tr>
            """)
        
        return f"""
        <div class="visualization">
            <h2 class="section-title">Detailed Mapping Table</h2>
            <table>
                <thead>
                    <tr>
                        <th>Source Column</th>
                        <th></th>
                        <th>Target Column</th>
                        <th>Confidence</th>
                        <th>Risk</th>
                        <th>Transform</th>
                    </tr>
                </thead>
                <tbody>
                    {"".join(rows)}
                </tbody>
            </table>
        </div>
        """
    
    def _create_footer(self) -> str:
        """Create HTML footer"""
        from datetime import datetime
        
        return f"""
        <div class="footer">
            <p>Generated by AI-Powered Data Migration System</p>
            <p>Report Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>
    </div>
</body>
</html>
"""
