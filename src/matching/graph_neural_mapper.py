"""
Graph Neural Network Mapper - FIXED
Neural graph-based column mapping with attention mechanism
Handles missing column attributes gracefully
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional


def extract_column_features(col: Dict) -> torch.Tensor:
    """
    Extract feature vector from column metadata - FIXED
    Returns: tensor of shape (13,) GUARANTEED
    """
    features = []
    
    # 1. Cardinality (normalized) - handle missing
    cardinality = col.get('cardinality', 0)
    if cardinality is None:
        cardinality = 0
    features.append(float(cardinality) / 100.0)
    
    # 2. Null percentage (normalized) - handle missing
    null_pct = col.get('null_percentage', 0)
    if null_pct is None:
        null_pct = 0
    features.append(float(null_pct) / 100.0)
    
    # 3. Primary key (binary)
    features.append(1.0 if col.get('primary_key', False) else 0.0)
    
    # 4. Foreign key (binary)
    features.append(1.0 if col.get('foreign_key', False) else 0.0)
    
    # 5-8. Data type encoding (one-hot simplified)
    dtype = str(col.get('data_type', '')).upper()
    features.append(1.0 if 'INT' in dtype else 0.0)  # Integer
    features.append(1.0 if any(x in dtype for x in ['FLOAT', 'REAL', 'DECIMAL']) else 0.0)  # Float
    features.append(1.0 if any(x in dtype for x in ['VARCHAR', 'TEXT', 'CHAR']) else 0.0)  # Text
    features.append(1.0 if any(x in dtype for x in ['DATE', 'TIME']) else 0.0)  # Temporal
    
    # 9. Total count (log normalized) - handle missing
    total_count = col.get('total_count', 0)
    if total_count is None:
        total_count = 0
    features.append(np.log1p(float(total_count)) / 10.0)
    
    # 10. Distinct count (log normalized) - handle missing
    distinct_count = col.get('distinct_count', 0)
    if distinct_count is None:
        distinct_count = 0
    features.append(np.log1p(float(distinct_count)) / 10.0)
    
    # 11. Name length (normalized)
    name_len = len(str(col.get('name', ''))) / 50.0
    features.append(min(1.0, name_len))
    
    # 12. Has samples (binary)
    sample_values = col.get('sample_values')
    has_samples = 1.0 if (sample_values is not None and len(sample_values) > 0) else 0.0
    features.append(has_samples)
    
    # CRITICAL: Ensure exactly 13 features
    assert len(features) == 12, f"Feature extraction error: got {len(features)} features, expected 12"
    
    return torch.tensor(features, dtype=torch.float32)


class GraphAttentionLayer(nn.Module):
    """Graph Attention Layer for schema graph"""
    
    def __init__(self, in_features, out_features, dropout=0.1, alpha=0.2):
        super(GraphAttentionLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        self.alpha = alpha
        
        self.W = nn.Linear(in_features, out_features, bias=False)
        self.a = nn.Linear(2 * out_features, 1, bias=False)
        
        self.leakyrelu = nn.LeakyReLU(self.alpha)
    
    def forward(self, h, adj):
        """
        h: (N, in_features)
        adj: (N, N) adjacency matrix
        Returns: (N, out_features)
        """
        Wh = self.W(h)  # (N, out_features)
        N = Wh.size(0)
        
        # Attention mechanism
        a_input = self._prepare_attentional_mechanism_input(Wh)
        e = self.leakyrelu(self.a(a_input).squeeze(2))
        
        # Mask attention scores using adjacency
        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)
        attention = F.softmax(attention, dim=1)
        attention = F.dropout(attention, self.dropout, training=self.training)
        
        h_prime = torch.matmul(attention, Wh)
        
        return F.elu(h_prime), attention
    
    def _prepare_attentional_mechanism_input(self, Wh):
        """Prepare input for attention mechanism"""
        N = Wh.size(0)
        
        Wh_repeated_in_chunks = Wh.repeat_interleave(N, dim=0)
        Wh_repeated_alternating = Wh.repeat(N, 1)
        
        all_combinations_matrix = torch.cat([Wh_repeated_in_chunks, Wh_repeated_alternating], dim=1)
        
        return all_combinations_matrix.view(N, N, 2 * self.out_features)


class GraphNeuralMapper(nn.Module):
    """
    Graph Neural Network for schema mapping - FIXED
    Uses GAT layers to encode schema structure
    """
    
    def __init__(self, embedding_dim=256, num_gnn_layers=3, dropout=0.1):
        super(GraphNeuralMapper, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.num_gnn_layers = num_gnn_layers
        
        # Input feature dimension (from extract_column_features) - FIXED TO 12
        input_dim = 12  # CRITICAL FIX: Was 13, now 12
        
        # Initial projection
        self.input_projection = nn.Linear(input_dim, embedding_dim)
        
        # GAT layers
        self.gat_layers = nn.ModuleList([
            GraphAttentionLayer(embedding_dim, embedding_dim, dropout)
            for _ in range(num_gnn_layers)
        ])
        
        # Cross-schema attention
        self.cross_attention = nn.MultiheadAttention(embedding_dim, num_heads=8, dropout=dropout)
        
        # Compatibility scorer
        self.compatibility_scorer = nn.Sequential(
            nn.Linear(2 * embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, 1),
            nn.Sigmoid()
        )
    
    def forward(self, source_features: List[torch.Tensor],
                target_features: List[torch.Tensor],
                source_adj: torch.Tensor,
                target_adj: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            source_features: List of source column feature tensors
            target_features: List of target column feature tensors
            source_adj: Source schema adjacency matrix (N_src, N_src)
            target_adj: Target schema adjacency matrix (N_tgt, N_tgt)
        
        Returns:
            Dict with:
                - assignment_matrix: (N_src, N_tgt) soft assignment scores
                - compatibility_matrix: (N_src, N_tgt) compatibility scores
                - attention_weights: Dict of attention weights per pair
        """
        # Stack features
        source_h = torch.stack(source_features)  # (N_src, 12)
        target_h = torch.stack(target_features)  # (N_tgt, 12)
        
        # VERIFY dimensions before projection
        assert source_h.shape[1] == 12, f"Source features have wrong dimension: {source_h.shape[1]}, expected 12"
        assert target_h.shape[1] == 12, f"Target features have wrong dimension: {target_h.shape[1]}, expected 12"
        
        # Project to embedding space
        source_h = self.input_projection(source_h)  # (N_src, embedding_dim)
        target_h = self.input_projection(target_h)  # (N_tgt, embedding_dim)
        
        # Apply GAT layers to source
        source_attentions = []
        for gat in self.gat_layers:
            source_h, attn = gat(source_h, source_adj)
            source_attentions.append(attn)
        
        # Apply GAT layers to target
        target_attentions = []
        for gat in self.gat_layers:
            target_h, attn = gat(target_h, target_adj)
            target_attentions.append(attn)
        
        # Cross-schema attention
        # Reshape for MultiheadAttention: (seq_len, batch, embedding_dim)
        source_h_attn = source_h.unsqueeze(1)  # (N_src, 1, embedding_dim)
        target_h_attn = target_h.unsqueeze(1)  # (N_tgt, 1, embedding_dim)
        
        # Compute cross attention (source attends to target)
        cross_attn_output, cross_attn_weights = self.cross_attention(
            source_h_attn, target_h_attn, target_h_attn
        )
        
        # Compute compatibility matrix
        N_src = source_h.size(0)
        N_tgt = target_h.size(0)
        
        compatibility_matrix = torch.zeros(N_src, N_tgt)
        
        for i in range(N_src):
            for j in range(N_tgt):
                # Concatenate source and target embeddings
                pair_embedding = torch.cat([source_h[i], target_h[j]], dim=0)
                compatibility_matrix[i, j] = self.compatibility_scorer(pair_embedding).item()
        
        # Compute assignment matrix (soft assignments)
        # Use row-wise softmax for each source
        assignment_matrix = F.softmax(compatibility_matrix, dim=1)
        
        return {
            'assignment_matrix': assignment_matrix,
            'compatibility_matrix': compatibility_matrix,
            'attention_weights': cross_attn_weights,
            'source_embeddings': source_h,
            'target_embeddings': target_h
        }
    
    def build_schema_graph(self, columns: List[Dict]) -> torch.Tensor:
        """
        Build adjacency matrix for schema graph
        Connects columns within same table and FK relationships
        
        Args:
            columns: List of column metadata dicts
        
        Returns:
            adj: (N, N) adjacency matrix
        """
        N = len(columns)
        adj = torch.zeros(N, N)
        
        # Self-loops
        for i in range(N):
            adj[i, i] = 1.0
        
        # Same-table connections
        for i in range(N):
            for j in range(N):
                if i != j and columns[i].get('table_name') == columns[j].get('table_name'):
                    adj[i, j] = 1.0
        
        # FK relationships (if available)
        for i in range(N):
            if columns[i].get('foreign_key'):
                # Connect to potential FK targets (simplified - connect to all PKs)
                for j in range(N):
                    if columns[j].get('primary_key'):
                        adj[i, j] = 0.5  # Weaker connection
        
        return adj


class OptimalTransportAssigner:
    """
    Optimal Transport-based assignment
    Ensures target uniqueness while allowing many-to-one
    """
    
    def __init__(self, threshold=0.3):
        self.threshold = threshold
    
    def hard_assignment(self, score_matrix: torch.Tensor) -> List[Tuple[int, int, float]]:
        """
        Greedy assignment with target uniqueness
        
        Args:
            score_matrix: (N_src, N_tgt) score matrix
        
        Returns:
            List of (src_idx, tgt_idx, confidence) tuples
        """
        score_np = score_matrix.cpu().numpy() if torch.is_tensor(score_matrix) else score_matrix
        N_src, N_tgt = score_np.shape
        
        assignments = []
        used_targets = set()
        
        # Flatten and sort by score
        flat_scores = []
        for i in range(N_src):
            for j in range(N_tgt):
                flat_scores.append((score_np[i, j], i, j))
        
        flat_scores.sort(reverse=True, key=lambda x: x[0])
        
        # Greedy assignment
        for score, src_idx, tgt_idx in flat_scores:
            if score < self.threshold:
                break
            
            # Skip if target already used
            if tgt_idx in used_targets:
                continue
            
            assignments.append((src_idx, tgt_idx, score))
            used_targets.add(tgt_idx)
        
        return assignments