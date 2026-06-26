"""
PediaTox GNN Architecture
Graph Neural Network for pediatric drug toxicity prediction.

Based on architectures from:
- UniTox (NeurIPS 2024): ChemProp-style message passing
- Molecular property prediction literature: GCN, GAT, AttentiveFP

This module implements multiple GNN variants for comparison.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GCNConv, GATConv, SAGEConv, GINConv,
    global_mean_pool, global_add_pool, global_max_pool,
    BatchNorm
)
from torch_geometric.data import Data, Batch
from typing import Optional, Tuple, List


class GNNEncoder(nn.Module):
    """
    Base GNN encoder for molecular graphs.
    Supports multiple convolution types: GCN, GAT, GraphSAGE, GIN
    """
    
    def __init__(
        self,
        node_dim: int = 170,
        edge_dim: int = 14,
        hidden_dim: int = 128,
        num_layers: int = 3,
        conv_type: str = 'GCN',
        dropout: float = 0.2,
        use_batch_norm: bool = True,
        use_edge_features: bool = False
    ):
        super().__init__()
        
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.conv_type = conv_type
        self.dropout = dropout
        self.use_edge_features = use_edge_features
        
        # Node embedding
        self.node_encoder = nn.Linear(node_dim, hidden_dim)
        
        # Edge embedding (if using edge features)
        if use_edge_features:
            self.edge_encoder = nn.Linear(edge_dim, hidden_dim)
        
        # Graph convolution layers
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList() if use_batch_norm else None
        
        for i in range(num_layers):
            self.convs.append(self._get_conv_layer(hidden_dim, hidden_dim, conv_type))
            if use_batch_norm:
                self.batch_norms.append(BatchNorm(hidden_dim))
    
    def _get_conv_layer(self, in_dim: int, out_dim: int, conv_type: str):
        """Create a graph convolution layer based on type."""
        if conv_type == 'GCN':
            return GCNConv(in_dim, out_dim)
        elif conv_type == 'GAT':
            return GATConv(in_dim, out_dim, heads=4, concat=False, dropout=self.dropout)
        elif conv_type == 'SAGE':
            return SAGEConv(in_dim, out_dim)
        elif conv_type == 'GIN':
            mlp = nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.ReLU(),
                nn.Linear(out_dim, out_dim)
            )
            return GINConv(mlp)
        else:
            raise ValueError(f"Unknown conv_type: {conv_type}")
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, 
                edge_attr: Optional[torch.Tensor] = None,
                batch: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass through the GNN encoder.
        
        Args:
            x: Node features [num_nodes, node_dim]
            edge_index: Edge connectivity [2, num_edges]
            edge_attr: Edge features [num_edges, edge_dim]
            batch: Batch assignment [num_nodes]
            
        Returns:
            Node embeddings [num_nodes, hidden_dim]
        """
        # Encode nodes
        x = self.node_encoder(x)
        
        # Message passing layers
        for i, conv in enumerate(self.convs):
            # Convolution
            if self.conv_type == 'GAT':
                x_new = conv(x, edge_index)
            else:
                x_new = conv(x, edge_index)
            
            # Batch norm
            if self.batch_norms is not None:
                x_new = self.batch_norms[i](x_new)
            
            # Activation + residual connection (after first layer)
            x_new = F.relu(x_new)
            if i > 0:
                x_new = x_new + x  # Residual
            
            # Dropout
            x_new = F.dropout(x_new, p=self.dropout, training=self.training)
            x = x_new
        
        return x


class PediaToxGNN(nn.Module):
    """
    Full GNN model for pediatric toxicity prediction.
    
    Architecture:
    1. GNN Encoder: Learn node (atom) representations
    2. Graph Pooling: Aggregate to molecule-level representation
    3. MLP Head: Classify as toxic/safe
    """
    
    def __init__(
        self,
        node_dim: int = 170,
        edge_dim: int = 14,
        hidden_dim: int = 128,
        num_gnn_layers: int = 3,
        num_mlp_layers: int = 2,
        conv_type: str = 'GCN',
        pooling: str = 'mean',
        dropout: float = 0.3,
        use_batch_norm: bool = True
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.pooling = pooling
        
        # GNN Encoder
        self.encoder = GNNEncoder(
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_layers=num_gnn_layers,
            conv_type=conv_type,
            dropout=dropout,
            use_batch_norm=use_batch_norm
        )
        
        # Pooling function
        if pooling == 'mean':
            self.pool = global_mean_pool
        elif pooling == 'add':
            self.pool = global_add_pool
        elif pooling == 'max':
            self.pool = global_max_pool
        else:
            raise ValueError(f"Unknown pooling: {pooling}")
        
        # MLP classifier head
        mlp_layers = []
        in_dim = hidden_dim
        for i in range(num_mlp_layers - 1):
            out_dim = hidden_dim // (2 ** (i + 1))
            out_dim = max(out_dim, 32)  # Minimum 32 units
            mlp_layers.extend([
                nn.Linear(in_dim, out_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            in_dim = out_dim
        
        # Final classification layer
        mlp_layers.append(nn.Linear(in_dim, 1))
        self.classifier = nn.Sequential(*mlp_layers)
    
    def forward(self, data: Data) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            data: PyG Data object with x, edge_index, edge_attr, batch
            
        Returns:
            Logits [batch_size, 1]
        """
        x = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr if hasattr(data, 'edge_attr') else None
        batch = data.batch if hasattr(data, 'batch') else torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        
        # GNN encoding
        node_embeddings = self.encoder(x, edge_index, edge_attr, batch)
        
        # Graph pooling
        graph_embedding = self.pool(node_embeddings, batch)
        
        # Classification
        logits = self.classifier(graph_embedding)
        
        return logits
    
    def predict_proba(self, data: Data) -> torch.Tensor:
        """Get probability predictions."""
        logits = self.forward(data)
        return torch.sigmoid(logits)


class AttentiveFP(nn.Module):
    """
    AttentiveFP-style model with attention-based graph readout.
    Inspired by "Pushing the Boundaries of Molecular Representation 
    for Drug Discovery with the Graph Attention Mechanism"
    """
    
    def __init__(
        self,
        node_dim: int = 170,
        edge_dim: int = 14,
        hidden_dim: int = 128,
        num_layers: int = 3,
        num_timesteps: int = 2,
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_timesteps = num_timesteps
        
        # Node encoder
        self.node_encoder = nn.Linear(node_dim, hidden_dim)
        
        # GAT layers
        self.gat_layers = nn.ModuleList()
        for _ in range(num_layers):
            self.gat_layers.append(
                GATConv(hidden_dim, hidden_dim, heads=4, concat=False, dropout=dropout)
            )
        
        # Attention-based readout
        self.readout_attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        # GRU for temporal readout
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, data: Data) -> torch.Tensor:
        x = data.x
        edge_index = data.edge_index
        batch = data.batch if hasattr(data, 'batch') else torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        
        # Node encoding
        x = self.node_encoder(x)
        x = F.relu(x)
        
        # GAT message passing
        for gat in self.gat_layers:
            x = gat(x, edge_index)
            x = F.relu(x)
            x = self.dropout(x)
        
        # Attention-based graph readout
        # Compute attention weights per node
        attention_weights = self.readout_attention(x)
        attention_weights = torch.softmax(attention_weights, dim=0)
        
        # Initial graph representation (weighted sum)
        graph_rep = global_mean_pool(x * attention_weights, batch)
        
        # Temporal readout with GRU
        for _ in range(self.num_timesteps):
            # Attend to nodes
            context = global_mean_pool(x, batch)
            graph_rep = self.gru(context, graph_rep)
        
        # Classify
        logits = self.classifier(graph_rep)
        
        return logits


def get_model(model_type: str = 'GCN', **kwargs) -> nn.Module:
    """
    Factory function to get a GNN model.
    
    Args:
        model_type: One of 'GCN', 'GAT', 'SAGE', 'GIN', 'AttentiveFP'
        **kwargs: Model hyperparameters
        
    Returns:
        Initialized model
    """
    if model_type in ['GCN', 'GAT', 'SAGE', 'GIN']:
        return PediaToxGNN(conv_type=model_type, **kwargs)
    elif model_type == 'AttentiveFP':
        return AttentiveFP(**kwargs)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


if __name__ == '__main__':
    # Quick test
    print("Testing GNN architectures...")
    
    # Create dummy data
    x = torch.randn(10, 170)  # 10 atoms, 170 features
    edge_index = torch.tensor([[0,1,2,3,4,5,6,7,8,9],
                                [1,2,3,4,5,6,7,8,9,0]], dtype=torch.long)
    batch = torch.zeros(10, dtype=torch.long)
    
    data = Data(x=x, edge_index=edge_index, batch=batch)
    
    for model_type in ['GCN', 'GAT', 'SAGE', 'GIN', 'AttentiveFP']:
        model = get_model(model_type, node_dim=170, hidden_dim=64, num_gnn_layers=2)
        model.eval()
        with torch.no_grad():
            out = model(data)
        print(f"{model_type}: output shape = {out.shape}")
    
    print("All models work!")
