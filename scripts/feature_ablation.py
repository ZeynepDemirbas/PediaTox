#!/usr/bin/env python3
"""
PediaTox Feature Ablation Study
=================================
Tests 4 conditions to quantify contribution of each feature modality:
  A: GNN only (graph structure only)
  B: FP only (Morgan fingerprints only)
  C: Hybrid (GNN + FP, current best architecture)
  D: GNN + Top-50 FP bits (selected important features)

All conditions evaluated via 5-fold stratified CV.

Usage:
    python scripts/feature_ablation.py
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
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, matthews_corrcoef
)
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data.mol_featurizer import MoleculeFeaturizer

MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

# Top 50 important fingerprint bits from interpretability analysis
TOP_50_BITS = [
    1380, 926, 935, 1873, 1057, 81, 1145, 1448, 650, 1916,
    338, 314, 97, 838, 389, 1468, 383, 1615, 1895, 695,
    2033, 378, 1152, 1011, 1745, 811, 1962, 1255, 618, 102,
    294, 318, 1535, 1570, 1243, 432, 666, 654, 1713, 718,
    1575, 1717, 84, 361, 1843, 1114, 892, 444, 745, 1115
]


# =============================================================================
# Ablation Models
# =============================================================================

class GNNOnly(nn.Module):
    """Condition A: GNN pathway only, no fingerprints."""

    def __init__(self, node_dim=170, hidden_dim=128, num_layers=3, dropout=0.3):
        super().__init__()
        self.node_encoder = nn.Linear(node_dim, hidden_dim)
        self.convs = nn.ModuleList([GCNConv(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
        self.dropout = nn.Dropout(dropout)
        self.pool = global_mean_pool

    def forward(self, data, fp):
        x = self.node_encoder(data.x)
        for conv, norm in zip(self.convs, self.norms):
            x_new = conv(x, data.edge_index)
            x_new = norm(x_new)
            x_new = torch.relu(x_new)
            x_new = self.dropout(x_new)
            x = x_new + x
        graph_emb = self.pool(x, data.batch)
        return self.classifier(graph_emb)


class FPOnly(nn.Module):
    """Condition B: Fingerprint pathway only, no GNN."""

    def __init__(self, fp_dim=2048, hidden_dim=128, dropout=0.3):
        super().__init__()
        self.fp_encoder = nn.Sequential(
            nn.Linear(fp_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, data, fp):
        fp_emb = self.fp_encoder(fp)
        return self.classifier(fp_emb)


class HybridGNNFP(nn.Module):
    """Condition C: Full hybrid (identical to best model)."""

    def __init__(self, node_dim=170, hidden_dim=128, fp_dim=2048, num_layers=3, dropout=0.3):
        super().__init__()
        self.node_encoder = nn.Linear(node_dim, hidden_dim)
        self.convs = nn.ModuleList([GCNConv(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.fp_encoder = nn.Sequential(
            nn.Linear(fp_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
        self.dropout = nn.Dropout(dropout)
        self.pool = global_mean_pool

    def forward(self, data, fp):
        x = self.node_encoder(data.x)
        for conv, norm in zip(self.convs, self.norms):
            x_new = conv(x, data.edge_index)
            x_new = norm(x_new)
            x_new = torch.relu(x_new)
            x_new = self.dropout(x_new)
            x = x_new + x
        graph_emb = self.pool(x, data.batch)
        fp_emb = self.fp_encoder(fp)
        combined = torch.cat([graph_emb, fp_emb], dim=1)
        return self.classifier(combined)


class GNNSelectedFP(nn.Module):
    """Condition D: GNN + top-50 selected fingerprint bits."""

    def __init__(self, node_dim=170, hidden_dim=128, fp_dim=50, num_layers=3, dropout=0.3):
        super().__init__()
        self.node_encoder = nn.Linear(node_dim, hidden_dim)
        self.convs = nn.ModuleList([GCNConv(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.fp_encoder = nn.Sequential(
            nn.Linear(fp_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
        self.dropout = nn.Dropout(dropout)
        self.pool = global_mean_pool

    def forward(self, data, fp):
        # fp here is already the selected 50 bits
        x = self.node_encoder(data.x)
        for conv, norm in zip(self.convs, self.norms):
            x_new = conv(x, data.edge_index)
            x_new = norm(x_new)
            x_new = torch.relu(x_new)
            x_new = self.dropout(x_new)
            x = x_new + x
        graph_emb = self.pool(x, data.batch)
        fp_emb = self.fp_encoder(fp)
        combined = torch.cat([graph_emb, fp_emb], dim=1)
        return self.classifier(combined)


# =============================================================================
# Data Loading
# =============================================================================

def load_all_data(data_dir, featurizer):
    """Load and merge all splits."""
    dfs = []
    for split in ['train', 'val', 'test']:
        path = os.path.join(data_dir, f'{split}.csv')
        if os.path.exists(path):
            dfs.append(pd.read_csv(path))
    df = pd.concat(dfs, ignore_index=True)

    graphs, fingerprints, labels = [], [], []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Loading"):
        smiles = row['smiles']
        graph = featurizer.smiles_to_graph(smiles)
        if graph is None:
            continue
        if graph.edge_attr is not None and graph.edge_attr.shape[0] > 0:
            if graph.edge_attr.shape[1] < 16:
                padding = torch.zeros(graph.edge_attr.shape[0], 16 - graph.edge_attr.shape[1])
                graph.edge_attr = torch.cat([graph.edge_attr, padding], dim=1)
        graph.y = torch.tensor([row['y_pediatric']], dtype=torch.float)
        mol = Chem.MolFromSmiles(smiles)
        fp = np.array(MORGAN_GEN.GetFingerprintAsNumPy(mol))
        graphs.append(graph)
        fingerprints.append(fp)
        labels.append(int(row['y_pediatric']))

    return graphs, np.array(fingerprints), np.array(labels)


def collate_fn(batch):
    graphs = [item[0] for item in batch]
    fps = torch.stack([item[1] for item in batch])
    return Batch.from_data_list(graphs), fps


class SubsetDataset:
    def __init__(self, graphs, fingerprints, indices, selected_bits=None):
        self.graphs = [graphs[i] for i in indices]
        if selected_bits is not None:
            self.fps = [torch.tensor(fingerprints[i][selected_bits], dtype=torch.float) for i in indices]
        else:
            self.fps = [torch.tensor(fingerprints[i], dtype=torch.float) for i in indices]

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx], self.fps[idx]


# =============================================================================
# Training
# =============================================================================

def train_and_evaluate(model_class, model_kwargs, train_idx, test_idx,
                       graphs, fingerprints, labels, seed, device,
                       selected_bits=None, lr=5e-4, pos_weight=0.1,
                       epochs=100, patience=20, batch_size=32):
    """Train and evaluate one model configuration."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Split train into train/val (90/10)
    pos_idx = [i for i, idx in enumerate(train_idx) if labels[idx] == 1]
    neg_idx = [i for i, idx in enumerate(train_idx) if labels[idx] == 0]
    np.random.shuffle(pos_idx)
    np.random.shuffle(neg_idx)

    n_val_pos = max(int(len(pos_idx) * 0.1), 1)
    n_val_neg = max(int(len(neg_idx) * 0.1), 1)

    val_local = pos_idx[:n_val_pos] + neg_idx[:n_val_neg]
    train_local = pos_idx[n_val_pos:] + neg_idx[n_val_neg:]

    actual_train = [train_idx[i] for i in train_local]
    actual_val = [train_idx[i] for i in val_local]

    train_ds = SubsetDataset(graphs, fingerprints, actual_train, selected_bits)
    val_ds = SubsetDataset(graphs, fingerprints, actual_val, selected_bits)
    test_ds = SubsetDataset(graphs, fingerprints, test_idx, selected_bits)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, drop_last=len(train_ds) > batch_size
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=max(len(val_ds), 1), collate_fn=collate_fn
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=max(len(test_ds), 1), collate_fn=collate_fn
    )

    model = model_class(**model_kwargs).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]).to(device))
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_auc = 0
    best_state = None
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for batch_data, batch_fp in train_loader:
            batch_data = batch_data.to(device)
            batch_fp = batch_fp.to(device)
            optimizer.zero_grad()
            logits = model(batch_data, batch_fp).squeeze(-1)
            loss = criterion(logits, batch_data.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        val_probs, val_labels_list = [], []
        with torch.no_grad():
            for batch_data, batch_fp in val_loader:
                batch_data = batch_data.to(device)
                batch_fp = batch_fp.to(device)
                probs = torch.sigmoid(model(batch_data, batch_fp).squeeze(-1))
                val_probs.extend(probs.cpu().numpy())
                val_labels_list.extend(batch_data.y.cpu().numpy())

        try:
            val_auc = roc_auc_score(val_labels_list, val_probs)
        except ValueError:
            val_auc = 0.5

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break

    # Test evaluation
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    test_probs, test_labels_list = [], []
    with torch.no_grad():
        for batch_data, batch_fp in test_loader:
            batch_data = batch_data.to(device)
            batch_fp = batch_fp.to(device)
            probs = torch.sigmoid(model(batch_data, batch_fp).squeeze(-1))
            test_probs.extend(probs.cpu().numpy())
            test_labels_list.extend(batch_data.y.cpu().numpy())

    test_probs = np.array(test_probs)
    test_labels_arr = np.array(test_labels_list)

    try:
        roc_auc = roc_auc_score(test_labels_arr, test_probs)
    except ValueError:
        roc_auc = 0.5

    best_ba = 0
    for t in np.arange(0.1, 0.95, 0.05):
        preds = (test_probs >= t).astype(int)
        ba = balanced_accuracy_score(test_labels_arr, preds)
        if ba > best_ba:
            best_ba = ba

    return {'roc_auc': roc_auc, 'balanced_accuracy': best_ba, 'val_auc': best_val_auc}


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='PediaTox Feature Ablation Study')
    parser.add_argument('--n_folds', type=int, default=5)
    parser.add_argument('--seeds_per_fold', type=int, default=3)
    parser.add_argument('--data_dir', type=str, default='data/processed')
    parser.add_argument('--save_dir', type=str, default='results/feature_ablation')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else
                          'mps' if torch.backends.mps.is_available() else 'cpu')

    print("=" * 70)
    print("PediaTox Feature Ablation Study")
    print("=" * 70)
    print(f"Device: {device}")

    featurizer = MoleculeFeaturizer()
    graphs, fingerprints, labels = load_all_data(args.data_dir, featurizer)
    print(f"\nMolecules: {len(graphs)}")

    # Define conditions
    conditions = {
        'A_GNN_only': {
            'model_class': GNNOnly,
            'model_kwargs': {'hidden_dim': 128, 'num_layers': 3, 'dropout': 0.3},
            'selected_bits': None,
        },
        'B_FP_only': {
            'model_class': FPOnly,
            'model_kwargs': {'fp_dim': 2048, 'hidden_dim': 128, 'dropout': 0.3},
            'selected_bits': None,
        },
        'C_Hybrid': {
            'model_class': HybridGNNFP,
            'model_kwargs': {'hidden_dim': 128, 'num_layers': 3, 'dropout': 0.3},
            'selected_bits': None,
        },
        'D_GNN_Top50FP': {
            'model_class': GNNSelectedFP,
            'model_kwargs': {'hidden_dim': 128, 'num_layers': 3, 'fp_dim': 50, 'dropout': 0.3},
            'selected_bits': TOP_50_BITS,
        },
    }

    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=42)
    seeds = [42, 123, 456][:args.seeds_per_fold]

    all_results = {}

    for cond_name, cond_config in conditions.items():
        print(f"\n{'=' * 60}")
        print(f"CONDITION: {cond_name}")
        print(f"{'=' * 60}")

        fold_aucs = []
        fold_bas = []

        for fold_idx, (train_idx, test_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
            seed_aucs = []
            for seed in seeds:
                result = train_and_evaluate(
                    model_class=cond_config['model_class'],
                    model_kwargs=cond_config['model_kwargs'],
                    train_idx=train_idx, test_idx=test_idx,
                    graphs=graphs, fingerprints=fingerprints, labels=labels,
                    seed=seed, device=device,
                    selected_bits=cond_config['selected_bits'],
                )
                seed_aucs.append(result['roc_auc'])

            fold_mean = np.mean(seed_aucs)
            fold_aucs.append(fold_mean)
            print(f"  Fold {fold_idx+1}: ROC-AUC = {fold_mean:.4f} "
                  f"(seeds: {[f'{a:.3f}' for a in seed_aucs]})")

        mean_auc = np.mean(fold_aucs)
        std_auc = np.std(fold_aucs)
        all_results[cond_name] = {
            'mean_roc_auc': mean_auc,
            'std_roc_auc': std_auc,
            'per_fold_auc': fold_aucs,
        }

        print(f"\n  {cond_name} SUMMARY: {mean_auc:.4f} +/- {std_auc:.4f}")

    # Final comparison
    print("\n" + "=" * 70)
    print("FEATURE ABLATION RESULTS")
    print("=" * 70)
    print(f"\n{'Condition':<20} {'Mean AUC':>10} {'Std':>8} {'vs Hybrid':>10}")
    print("-" * 50)

    hybrid_auc = all_results['C_Hybrid']['mean_roc_auc']
    for name, res in sorted(all_results.items(), key=lambda x: x[1]['mean_roc_auc'], reverse=True):
        delta = res['mean_roc_auc'] - hybrid_auc
        delta_str = f"{'+' if delta >= 0 else ''}{delta:.4f}"
        print(f"{name:<20} {res['mean_roc_auc']:>10.4f} {res['std_roc_auc']:>8.4f} {delta_str:>10}")

    # Save results
    os.makedirs(args.save_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    summary = {
        'experiment': 'feature_ablation',
        'conditions': {k: {**v, 'model': conditions[k]['model_class'].__name__} for k, v in all_results.items()},
        'comparison_baseline': 'C_Hybrid',
        'n_folds': args.n_folds,
        'seeds_per_fold': args.seeds_per_fold,
        'timestamp': timestamp,
    }

    path = os.path.join(args.save_dir, f'ablation_results_{timestamp}.json')
    with open(path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\nResults saved to {path}")


if __name__ == '__main__':
    main()
