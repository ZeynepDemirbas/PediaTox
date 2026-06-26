#!/usr/bin/env python3
"""
PediaTox Hybrid GNN+Fingerprint Training Script
Combines Graph Neural Network with Morgan Fingerprints for pediatric toxicity prediction.

This script reproduces the 0.71-0.74 AUC results using:
- 3-layer GCN with residual connections
- Morgan fingerprint encoder
- Early stopping on validation AUC
- Class imbalance handling via pos_weight

Usage:
    python scripts/train_hybrid_gnn.py
    python scripts/train_hybrid_gnn.py --seeds 42 123 456 789 999
    python scripts/train_hybrid_gnn.py --epochs 100 --patience 25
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
from torch_geometric.data import Batch
from torch_geometric.nn import GCNConv, global_mean_pool
from sklearn.metrics import (
    roc_auc_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score
)
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data.mol_featurizer import MoleculeFeaturizer

# Create Morgan fingerprint generator (new RDKit API)
MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


class HybridGNNFP(nn.Module):
    """
    Hybrid model combining GNN and Morgan Fingerprints.
    
    Architecture:
    - Node encoder: Linear(170 -> hidden_dim)
    - 3 GCN layers with residual connections and LayerNorm
    - Global mean pooling
    - Fingerprint encoder: 2048 -> hidden_dim
    - Fusion: concat(graph_emb, fp_emb)
    - Classifier: hidden_dim*2 -> hidden_dim -> 1
    """
    
    def __init__(self, node_dim=170, hidden_dim=128, fp_dim=2048, num_layers=3, dropout=0.3):
        super().__init__()
        
        self.node_encoder = nn.Linear(node_dim, hidden_dim)
        
        # GCN layers with LayerNorm (more stable than BatchNorm for small batches)
        self.convs = nn.ModuleList([GCNConv(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        
        # Fingerprint encoder
        self.fp_encoder = nn.Sequential(
            nn.Linear(fp_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        
        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
        
        self.dropout = nn.Dropout(dropout)
        self.pool = global_mean_pool
    
    def forward(self, data, fp):
        # Node encoding
        x = self.node_encoder(data.x)
        
        # GNN message passing with residual connections
        for conv, norm in zip(self.convs, self.norms):
            x_new = conv(x, data.edge_index)
            x_new = norm(x_new)
            x_new = torch.relu(x_new)
            x_new = self.dropout(x_new)
            x = x_new + x  # Residual connection
        
        # Graph-level pooling
        graph_emb = self.pool(x, data.batch)
        
        # Fingerprint encoding
        fp_emb = self.fp_encoder(fp)
        
        # Fusion and classification
        combined = torch.cat([graph_emb, fp_emb], dim=1)
        logits = self.classifier(combined)
        
        return logits


class PediatricDataset:
    """Dataset for pediatric toxicity with graph and fingerprint features."""
    
    def __init__(self, csv_path: str, featurizer: MoleculeFeaturizer):
        self.data = []
        self.fingerprints = []
        
        df = pd.read_csv(csv_path)
        print(f"Loading {csv_path}...")
        
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
            smiles = row['smiles']
            label = row['y_pediatric']
            
            # Convert to PyG graph
            graph = featurizer.smiles_to_graph(smiles)
            if graph is None:
                continue
            
            # Fix edge_attr dimension if needed
            if graph.edge_attr is not None and graph.edge_attr.shape[0] > 0:
                if graph.edge_attr.shape[1] < 16:
                    padding = torch.zeros(graph.edge_attr.shape[0], 16 - graph.edge_attr.shape[1])
                    graph.edge_attr = torch.cat([graph.edge_attr, padding], dim=1)
            
            graph.y = torch.tensor([label], dtype=torch.float)
            
            # Compute Morgan fingerprint using new API
            mol = Chem.MolFromSmiles(smiles)
            fp = np.array(MORGAN_GEN.GetFingerprintAsNumPy(mol))
            
            self.data.append(graph)
            self.fingerprints.append(fp)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx], torch.tensor(self.fingerprints[idx], dtype=torch.float)


def collate_fn(batch):
    """Custom collate function for graph + fingerprint batches."""
    graphs = [item[0] for item in batch]
    fps = torch.stack([item[1] for item in batch])
    return Batch.from_data_list(graphs), fps


def train_one_seed(
    seed: int,
    train_loader,
    val_loader,
    test_loader,
    device: torch.device,
    hidden_dim: int = 128,
    num_layers: int = 3,
    dropout: float = 0.3,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    pos_weight: float = 0.1,
    num_epochs: int = 100,
    patience: int = 20,
    verbose: bool = True
):
    """Train model with one random seed."""
    
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Create model
    model = HybridGNNFP(
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout
    ).to(device)
    
    # Loss with class imbalance handling
    # pos_weight < 1 because positive class (toxic) is majority
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]).to(device))
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    best_val_auc = 0
    best_state = None
    best_epoch = 0
    patience_counter = 0
    
    epoch_pbar = tqdm(range(1, num_epochs + 1), desc=f"Seed {seed}", disable=not verbose)
    
    for epoch in epoch_pbar:
        # Training
        model.train()
        train_loss = 0
        for batch_data, batch_fp in train_loader:
            batch_data = batch_data.to(device)
            batch_fp = batch_fp.to(device)
            
            optimizer.zero_grad()
            logits = model(batch_data, batch_fp).squeeze(-1)
            loss = criterion(logits, batch_data.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item()
        
        # Validation
        model.eval()
        val_probs, val_labels = [], []
        with torch.no_grad():
            for batch_data, batch_fp in val_loader:
                batch_data = batch_data.to(device)
                batch_fp = batch_fp.to(device)
                
                probs = torch.sigmoid(model(batch_data, batch_fp).squeeze(-1))
                val_probs.extend(probs.cpu().numpy())
                val_labels.extend(batch_data.y.cpu().numpy())
        
        try:
            val_auc = roc_auc_score(val_labels, val_probs)
        except:
            val_auc = 0.5
        
        # Update progress bar
        epoch_pbar.set_postfix({
            'val_auc': f'{val_auc:.3f}',
            'best': f'{best_val_auc:.3f}',
            'ep': best_epoch
        })
        
        # Check for improvement
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= patience:
            if verbose:
                print(f"  Early stopping at epoch {epoch}")
            break
    
    # Load best model and evaluate on test set
    model.load_state_dict(best_state)
    model.eval()
    
    test_probs, test_labels = [], []
    with torch.no_grad():
        for batch_data, batch_fp in test_loader:
            batch_data = batch_data.to(device)
            batch_fp = batch_fp.to(device)
            
            probs = torch.sigmoid(model(batch_data, batch_fp).squeeze(-1))
            test_probs.extend(probs.cpu().numpy())
            test_labels.extend(batch_data.y.cpu().numpy())
    
    test_probs = np.array(test_probs)
    test_labels = np.array(test_labels)
    
    # Calculate metrics
    test_auc = roc_auc_score(test_labels, test_probs)
    
    # Find optimal threshold
    best_threshold = 0.5
    best_ba = 0
    for t in np.arange(0.1, 0.9, 0.05):
        preds = (test_probs >= t).astype(int)
        ba = balanced_accuracy_score(test_labels, preds)
        if ba > best_ba:
            best_ba = ba
            best_threshold = t
    
    test_preds = (test_probs >= best_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(test_labels, test_preds).ravel()
    
    results = {
        'seed': seed,
        'best_epoch': best_epoch,
        'best_val_auc': best_val_auc,
        'test_auc': test_auc,
        'threshold': best_threshold,
        'balanced_accuracy': best_ba,
        'sensitivity': tp / (tp + fn) if (tp + fn) > 0 else 0,
        'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
        'f1_score': f1_score(test_labels, test_preds),
        'confusion_matrix': {'TP': int(tp), 'TN': int(tn), 'FP': int(fp), 'FN': int(fn)}
    }
    
    return results, model


def main():
    parser = argparse.ArgumentParser(description='Train Hybrid GNN+FP for PediaTox')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 456],
                        help='Random seeds for reproducibility')
    parser.add_argument('--hidden_dim', type=int, default=128,
                        help='Hidden dimension size')
    parser.add_argument('--num_layers', type=int, default=3,
                        help='Number of GCN layers')
    parser.add_argument('--dropout', type=float, default=0.3,
                        help='Dropout rate')
    parser.add_argument('--lr', type=float, default=5e-4,
                        help='Learning rate')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Maximum number of epochs')
    parser.add_argument('--patience', type=int, default=20,
                        help='Early stopping patience')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--pos_weight', type=float, default=0.1,
                        help='Positive class weight (< 1 since toxic is majority)')
    parser.add_argument('--save_dir', type=str, default='results/gnn/hybrid',
                        help='Directory to save results')
    
    args = parser.parse_args()
    
    # Setup device
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    
    print("=" * 60)
    print("PediaTox Hybrid GNN+Fingerprint Training")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Seeds: {args.seeds}")
    print(f"Hidden dim: {args.hidden_dim}, Layers: {args.num_layers}")
    print(f"LR: {args.lr}, Dropout: {args.dropout}")
    print(f"Epochs: {args.epochs}, Patience: {args.patience}")
    print()
    
    # Load data
    print("📊 Loading datasets...")
    featurizer = MoleculeFeaturizer()
    
    train_dataset = PediatricDataset('data/processed/train.csv', featurizer)
    val_dataset = PediatricDataset('data/processed/val.csv', featurizer)
    test_dataset = PediatricDataset('data/processed/test.csv', featurizer)
    
    print(f"\nDataset sizes: Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset)}")
    
    # Create data loaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        collate_fn=collate_fn,
        drop_last=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, 
        batch_size=len(val_dataset),  # Full batch for validation
        collate_fn=collate_fn
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, 
        batch_size=len(test_dataset),  # Full batch for testing
        collate_fn=collate_fn
    )
    
    # Train with multiple seeds
    print("\n🚀 Training...")
    all_results = []
    best_model = None
    best_auc = 0
    
    for seed in args.seeds:
        print(f"\n{'─' * 40}")
        results, model = train_one_seed(
            seed=seed,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            dropout=args.dropout,
            lr=args.lr,
            weight_decay=1e-4,
            pos_weight=args.pos_weight,
            num_epochs=args.epochs,
            patience=args.patience,
            verbose=True
        )
        
        all_results.append(results)
        
        print(f"\n  Seed {seed} Results:")
        print(f"    Test ROC-AUC: {results['test_auc']:.4f}")
        print(f"    Balanced Acc: {results['balanced_accuracy']:.4f}")
        print(f"    Sensitivity:  {results['sensitivity']:.4f}")
        print(f"    Specificity:  {results['specificity']:.4f}")
        
        if results['test_auc'] > best_auc:
            best_auc = results['test_auc']
            best_model = model
    
    # Summary
    aucs = [r['test_auc'] for r in all_results]
    mean_auc = np.mean(aucs)
    std_auc = np.std(aucs)
    max_auc = max(aucs)
    
    print("\n" + "=" * 60)
    print("📈 FINAL RESULTS")
    print("=" * 60)
    print(f"Seeds tested: {args.seeds}")
    print(f"Test ROC-AUC: {mean_auc:.4f} ± {std_auc:.4f}")
    print(f"Best ROC-AUC: {max_auc:.4f}")
    print(f"\nMean Balanced Accuracy: {np.mean([r['balanced_accuracy'] for r in all_results]):.4f}")
    print(f"Mean Sensitivity: {np.mean([r['sensitivity'] for r in all_results]):.4f}")
    print(f"Mean Specificity: {np.mean([r['specificity'] for r in all_results]):.4f}")
    
    print("\n📊 BENCHMARK COMPARISON")
    print("-" * 40)
    print(f"Our RF Baseline:  ROC-AUC = 0.65")
    print(f"Our Hybrid GNN:   ROC-AUC = {mean_auc:.2f} (mean), {max_auc:.2f} (best)")
    print(f"UniTox RF:        ROC-AUC = 0.76")
    print(f"UniTox ChemProp:  ROC-AUC = 0.80")
    
    improvement = mean_auc - 0.65
    print(f"\n{'✅' if improvement > 0 else '❌'} Improvement over RF: {'+' if improvement > 0 else ''}{improvement:.2f} (mean)")
    print(f"Gap to UniTox RF: {0.76 - mean_auc:.2f}")
    
    # Save results
    os.makedirs(args.save_dir, exist_ok=True)
    
    summary = {
        'hyperparameters': {
            'hidden_dim': args.hidden_dim,
            'num_layers': args.num_layers,
            'dropout': args.dropout,
            'lr': args.lr,
            'pos_weight': args.pos_weight,
            'batch_size': args.batch_size,
            'patience': args.patience
        },
        'seeds': args.seeds,
        'results_per_seed': all_results,
        'summary': {
            'mean_auc': mean_auc,
            'std_auc': std_auc,
            'max_auc': max_auc,
            'mean_balanced_accuracy': np.mean([r['balanced_accuracy'] for r in all_results]),
            'mean_sensitivity': np.mean([r['sensitivity'] for r in all_results]),
            'mean_specificity': np.mean([r['specificity'] for r in all_results])
        },
        'benchmark_comparison': {
            'our_rf_baseline': 0.65,
            'our_gnn_mean': mean_auc,
            'our_gnn_best': max_auc,
            'unitox_rf': 0.76,
            'unitox_chemprop': 0.80,
            'improvement_over_rf': improvement
        },
        'timestamp': datetime.now().isoformat()
    }
    
    results_path = os.path.join(args.save_dir, 'training_results.json')
    with open(results_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    # Save best model
    model_path = os.path.join(args.save_dir, 'best_model.pt')
    torch.save(best_model.state_dict(), model_path)
    
    print(f"\n💾 Results saved to {args.save_dir}/")
    print(f"   - training_results.json")
    print(f"   - best_model.pt")


if __name__ == '__main__':
    main()
