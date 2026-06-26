#!/usr/bin/env python3
"""
PediaTox Transfer Learning - Phase 1: Pre-training on UniTox
=============================================================
Pre-trains a GNN encoder on the full UniTox dataset (1,349 drugs, 8 toxicity endpoints)
to learn general "toxic chemistry" patterns before fine-tuning on pediatric data.

The pre-trained encoder captures:
- Reactive functional groups
- Lipophilicity patterns
- Drug-like structure features

Usage:
    python scripts/pretrain_unitox.py
    python scripts/pretrain_unitox.py --epochs 150 --hidden_dim 256
"""

import sys
import os
import json
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch_geometric.data import Batch
from torch_geometric.nn import GCNConv, global_mean_pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.data.mol_featurizer import MoleculeFeaturizer

# Create Morgan fingerprint generator (new RDKit API)
MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


# =============================================================================
# MODEL ARCHITECTURE (Modular for Transfer Learning)
# =============================================================================

class GNNEncoder(nn.Module):
    """
    Graph Neural Network Encoder.
    This is the part that will be pre-trained and then transferred.
    
    Architecture:
    - Node encoder: Linear(node_dim -> hidden_dim)
    - N GCN layers with residual connections and LayerNorm
    - Global mean pooling
    """
    
    def __init__(self, node_dim: int = 170, hidden_dim: int = 128, num_layers: int = 3, dropout: float = 0.3):
        super().__init__()
        
        self.node_encoder = nn.Linear(node_dim, hidden_dim)
        
        # GCN layers with LayerNorm
        self.convs = nn.ModuleList([GCNConv(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        
        self.dropout = nn.Dropout(dropout)
        self.pool = global_mean_pool
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
    
    def forward(self, data):
        x = self.node_encoder(data.x)
        
        for conv, norm in zip(self.convs, self.norms):
            x_new = conv(x, data.edge_index)
            x_new = norm(x_new)
            x_new = torch.relu(x_new)
            x_new = self.dropout(x_new)
            x = x_new + x  # Residual
        
        # Global pooling
        graph_emb = self.pool(x, data.batch)
        return graph_emb
    
    def freeze_layers(self, num_frozen: int = 2):
        """Freeze the first N GCN layers for transfer learning."""
        # Freeze node encoder
        for param in self.node_encoder.parameters():
            param.requires_grad = False
        
        # Freeze first N conv layers
        for i in range(min(num_frozen, len(self.convs))):
            for param in self.convs[i].parameters():
                param.requires_grad = False
            for param in self.norms[i].parameters():
                param.requires_grad = False
        
        print(f"Frozen: node_encoder + first {num_frozen} GCN layers")
    
    def unfreeze_all(self):
        """Unfreeze all layers."""
        for param in self.parameters():
            param.requires_grad = True
        print("Unfrozen: all layers")


class FingerprintEncoder(nn.Module):
    """Morgan fingerprint encoder."""
    
    def __init__(self, fp_dim: int = 2048, hidden_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(fp_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.hidden_dim = hidden_dim
    
    def forward(self, fp):
        return self.encoder(fp)


class MultiTaskToxicityModel(nn.Module):
    """
    Multi-task model for pre-training on 8 UniTox toxicity endpoints.
    
    Architecture:
    - GNN Encoder -> graph embedding (hidden_dim)
    - FP Encoder -> fp embedding (hidden_dim)
    - Fusion: concat(graph_emb, fp_emb) = 2*hidden_dim
    - Shared hidden layer -> 8 output heads (one per toxicity type)
    """
    
    def __init__(self, node_dim: int = 170, hidden_dim: int = 128, fp_dim: int = 2048,
                 num_layers: int = 3, dropout: float = 0.3, num_tasks: int = 8):
        super().__init__()
        
        self.gnn_encoder = GNNEncoder(node_dim, hidden_dim, num_layers, dropout)
        self.fp_encoder = FingerprintEncoder(fp_dim, hidden_dim, dropout)
        
        # Shared representation layer
        self.shared = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        
        # Task-specific heads
        self.heads = nn.ModuleList([
            nn.Linear(hidden_dim, 1) for _ in range(num_tasks)
        ])
        
        self.hidden_dim = hidden_dim
        self.num_tasks = num_tasks
    
    def forward(self, data, fp):
        graph_emb = self.gnn_encoder(data)
        fp_emb = self.fp_encoder(fp)
        
        combined = torch.cat([graph_emb, fp_emb], dim=1)
        shared = self.shared(combined)
        
        # Output for each task
        outputs = [head(shared) for head in self.heads]
        return torch.cat(outputs, dim=1)  # [batch, num_tasks]
    
    def get_encoder_state_dict(self):
        """Get state dict for transfer learning (encoder only)."""
        return {
            'gnn_encoder': self.gnn_encoder.state_dict(),
            'fp_encoder': self.fp_encoder.state_dict(),
        }


# =============================================================================
# DATASET
# =============================================================================

class UniToxDataset:
    """Dataset for UniTox multi-task pre-training."""
    
    TOXICITY_ENDPOINTS = [
        'cardio_toxicity_binary_rating_0_1',
        'dermatological_toxicity_binary_rating_0_1',
        'hematological_binary_rating_0_1',
        'infertility_binary_rating_0_1',
        'liver_toxicity_binary_rating_0_1',
        'ototoxicity_binary_rating_0_1',
        'pulmonary_toxicity_binary_rating_0_1',
        'renal_toxicity_binary_rating_0_1',
    ]
    
    TOXICITY_NAMES = [
        'Cardiotoxicity',
        'Dermatological',
        'Hematological',
        'Infertility',
        'Liver',
        'Ototoxicity',
        'Pulmonary',
        'Renal',
    ]
    
    def __init__(self, csv_path: str, featurizer: MoleculeFeaturizer):
        self.data = []
        self.fingerprints = []
        self.labels = []
        self.smiles_list = []
        
        df = pd.read_csv(csv_path)
        print(f"\nLoading UniTox from {csv_path}...")
        print(f"Total drugs: {len(df)}")
        
        skipped = 0
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing molecules"):
            smiles = row['smiles']
            if pd.isna(smiles):
                skipped += 1
                continue
            
            # Get toxicity labels for all endpoints
            labels = []
            valid = True
            for endpoint in self.TOXICITY_ENDPOINTS:
                val = row[endpoint]
                if pd.isna(val):
                    valid = False
                    break
                labels.append(float(val))
            
            if not valid:
                skipped += 1
                continue
            
            # Convert to PyG graph
            graph = featurizer.smiles_to_graph(smiles)
            if graph is None:
                skipped += 1
                continue
            
            # Fix edge_attr dimension if needed
            if graph.edge_attr is not None and graph.edge_attr.shape[0] > 0:
                if graph.edge_attr.shape[1] < 16:
                    padding = torch.zeros(graph.edge_attr.shape[0], 16 - graph.edge_attr.shape[1])
                    graph.edge_attr = torch.cat([graph.edge_attr, padding], dim=1)
            
            # Compute Morgan fingerprint using new API
            mol = Chem.MolFromSmiles(smiles)
            fp = np.array(MORGAN_GEN.GetFingerprintAsNumPy(mol))
            
            self.data.append(graph)
            self.fingerprints.append(fp)
            self.labels.append(labels)
            self.smiles_list.append(smiles)
        
        self.labels = np.array(self.labels)
        print(f"Loaded {len(self.data)} molecules, skipped {skipped}")
        
        # Print label distribution per endpoint
        print("\nLabel distribution per endpoint:")
        for i, name in enumerate(self.TOXICITY_NAMES):
            pos = self.labels[:, i].sum()
            neg = len(self.labels) - pos
            print(f"  {name}: Toxic={int(pos)}, Non-toxic={int(neg)}, Ratio={pos/len(self.labels):.2%}")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return (
            self.data[idx],
            torch.tensor(self.fingerprints[idx], dtype=torch.float),
            torch.tensor(self.labels[idx], dtype=torch.float),
        )
    
    def get_pos_weights(self):
        """Compute positive class weights for BCEWithLogitsLoss."""
        pos_weights = []
        for i in range(8):
            n_pos = self.labels[:, i].sum()
            n_neg = len(self.labels) - n_pos
            if n_pos > 0:
                pos_weights.append(n_neg / n_pos)
            else:
                pos_weights.append(1.0)
        return torch.tensor(pos_weights, dtype=torch.float)


def collate_fn(batch):
    """Custom collate function for graph + fingerprint + multi-label batches."""
    graphs = [item[0] for item in batch]
    fps = torch.stack([item[1] for item in batch])
    labels = torch.stack([item[2] for item in batch])
    return Batch.from_data_list(graphs), fps, labels


# =============================================================================
# TRAINING
# =============================================================================

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    num_batches = 0
    
    for batch_data, batch_fp, batch_labels in loader:
        batch_data = batch_data.to(device)
        batch_fp = batch_fp.to(device)
        batch_labels = batch_labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(batch_data, batch_fp)
        loss = criterion(outputs, batch_labels)
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches


def evaluate(model, loader, device):
    model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch_data, batch_fp, batch_labels in loader:
            batch_data = batch_data.to(device)
            batch_fp = batch_fp.to(device)
            
            outputs = model(batch_data, batch_fp)
            probs = torch.sigmoid(outputs)
            
            all_preds.append(probs.cpu().numpy())
            all_labels.append(batch_labels.numpy())
    
    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)
    
    # Compute AUC for each endpoint
    aucs = []
    for i in range(8):
        try:
            auc = roc_auc_score(all_labels[:, i], all_preds[:, i])
            aucs.append(auc)
        except ValueError:
            aucs.append(0.5)  # Default if only one class present
    
    return aucs, np.mean(aucs)


def main():
    parser = argparse.ArgumentParser(description='Pre-train GNN on UniTox dataset')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--hidden_dim', type=int, default=128, help='Hidden dimension')
    parser.add_argument('--num_layers', type=int, default=3, help='Number of GCN layers')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout rate')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--patience', type=int, default=20, help='Early stopping patience')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()
    
    print("=" * 70)
    print("PediaTox Transfer Learning - Phase 1: Pre-training on UniTox")
    print("=" * 70)
    print(f"\nConfiguration:")
    for k, v in vars(args).items():
        print(f"  {k}: {v}")
    
    # Set seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Device
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"\nDevice: {device}")
    
    # Load data
    featurizer = MoleculeFeaturizer()
    data_path = PROJECT_ROOT / 'data' / 'raw' / 'UniTox' / 'Data' / 'UniTox-Small-Molecule-Benchmark.csv'
    dataset = UniToxDataset(str(data_path), featurizer)
    
    # Split data (80/10/10)
    n = len(dataset)
    indices = np.arange(n)
    np.random.shuffle(indices)
    
    train_idx = indices[:int(0.8 * n)]
    val_idx = indices[int(0.8 * n):int(0.9 * n)]
    test_idx = indices[int(0.9 * n):]
    
    print(f"\nData split: Train={len(train_idx)}, Val={len(val_idx)}, Test={len(test_idx)}")
    
    # Create data loaders
    train_data = [dataset[i] for i in train_idx]
    val_data = [dataset[i] for i in val_idx]
    test_data = [dataset[i] for i in test_idx]
    
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    
    # Create model
    model = MultiTaskToxicityModel(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    
    # Loss with class weights (handle imbalance)
    pos_weights = dataset.get_pos_weights().to(device)
    print(f"\nPositive class weights (neg/pos ratio):")
    for i, name in enumerate(UniToxDataset.TOXICITY_NAMES):
        print(f"  {name}: {pos_weights[i].item():.2f}")
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # Training loop
    best_val_auc = 0
    best_epoch = 0
    patience_counter = 0
    history = {'train_loss': [], 'val_auc': [], 'val_aucs_per_task': []}
    
    print("\n" + "=" * 70)
    print("Training Progress")
    print("=" * 70)
    
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_aucs, val_mean_auc = evaluate(model, val_loader, device)
        scheduler.step()
        
        history['train_loss'].append(train_loss)
        history['val_auc'].append(val_mean_auc)
        history['val_aucs_per_task'].append(val_aucs)
        
        if val_mean_auc > best_val_auc:
            best_val_auc = val_mean_auc
            best_epoch = epoch
            patience_counter = 0
            
            # Save best model
            save_dir = PROJECT_ROOT / 'results' / 'pretrained'
            save_dir.mkdir(parents=True, exist_ok=True)
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'encoder_state_dict': model.get_encoder_state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_auc': val_mean_auc,
                'val_aucs': val_aucs,
                'args': vars(args),
            }, save_dir / 'pretrained_model.pt')
        else:
            patience_counter += 1
        
        # Progress output
        if epoch % 5 == 0 or epoch == 1:
            lr = optimizer.param_groups[0]['lr']
            aucs_str = ', '.join([f"{a:.3f}" for a in val_aucs])
            print(f"Epoch {epoch:3d}/{args.epochs} | Loss: {train_loss:.4f} | Val AUC: {val_mean_auc:.4f} | LR: {lr:.2e}")
            print(f"          Per-task AUCs: [{aucs_str}]")
        
        if patience_counter >= args.patience:
            print(f"\nEarly stopping at epoch {epoch} (no improvement for {args.patience} epochs)")
            break
    
    # Final evaluation
    print("\n" + "=" * 70)
    print("Final Evaluation on Test Set")
    print("=" * 70)
    
    # Load best model
    checkpoint = torch.load(save_dir / 'pretrained_model.pt', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_aucs, test_mean_auc = evaluate(model, test_loader, device)
    
    print(f"\nBest validation AUC: {best_val_auc:.4f} (epoch {best_epoch})")
    print(f"\nTest Set Results:")
    print(f"  Mean AUC: {test_mean_auc:.4f}")
    print(f"\nPer-endpoint AUC:")
    for name, auc in zip(UniToxDataset.TOXICITY_NAMES, test_aucs):
        print(f"  {name:20s}: {auc:.4f}")
    
    # Save results
    results = {
        'args': vars(args),
        'best_epoch': best_epoch,
        'best_val_auc': best_val_auc,
        'test_mean_auc': test_mean_auc,
        'test_aucs': {name: auc for name, auc in zip(UniToxDataset.TOXICITY_NAMES, test_aucs)},
        'history': history,
        'timestamp': datetime.now().isoformat(),
    }
    
    with open(save_dir / 'pretrain_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✅ Pre-training complete!")
    print(f"   Encoder saved to: {save_dir / 'pretrained_model.pt'}")
    print(f"   Results saved to: {save_dir / 'pretrain_results.json'}")
    
    # Compare with UniTox benchmarks
    print("\n" + "=" * 70)
    print("Comparison with UniTox Benchmarks")
    print("=" * 70)
    print(f"\n{'Method':<30} {'Mean AUC':<12}")
    print("-" * 42)
    print(f"{'UniTox RF (Morgan FP)':<30} {'~0.76':<12}")
    print(f"{'UniTox ChemProp (GNN)':<30} {'~0.80':<12}")
    print(f"{'Our Pre-trained GNN+FP':<30} {test_mean_auc:<12.4f}")
    
    if test_mean_auc >= 0.76:
        print("\n🎉 Matches or exceeds UniTox RF baseline!")
    elif test_mean_auc >= 0.72:
        print("\n✓ Competitive with UniTox baselines")
    else:
        print("\n⚠ Below UniTox baselines - may need tuning")


if __name__ == '__main__':
    main()
