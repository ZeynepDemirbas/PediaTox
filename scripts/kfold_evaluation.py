#!/usr/bin/env python3
"""
PediaTox 5-Fold Stratified Cross-Validation
=============================================
Provides robust ROC-AUC estimation instead of single-split evaluation.
Uses the same HybridGNNFP architecture as the best model.

Usage:
    python scripts/kfold_evaluation.py
    python scripts/kfold_evaluation.py --n_folds 5 --seeds_per_fold 3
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
from torch_geometric.data import Batch, Data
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

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data.mol_featurizer import MoleculeFeaturizer

# Morgan fingerprint generator
MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


# =============================================================================
# Model (identical to scripts/train_hybrid_gnn.py:51-114)
# =============================================================================

class HybridGNNFP(nn.Module):
    """Hybrid GNN + Morgan Fingerprint model."""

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


# =============================================================================
# Dataset
# =============================================================================

def load_all_data(data_dir: str, featurizer: MoleculeFeaturizer):
    """Load and merge all splits into a single dataset."""
    dfs = []
    for split in ['train', 'val', 'test']:
        path = os.path.join(data_dir, f'{split}.csv')
        if os.path.exists(path):
            dfs.append(pd.read_csv(path))
    df = pd.concat(dfs, ignore_index=True)
    print(f"Total drugs loaded: {len(df)}")
    print(f"  Toxic: {df['y_pediatric'].sum():.0f} ({df['y_pediatric'].mean()*100:.1f}%)")
    print(f"  Non-toxic: {(1 - df['y_pediatric']).sum():.0f}")

    graphs = []
    fingerprints = []
    labels = []
    valid_indices = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Featurizing molecules"):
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
        valid_indices.append(idx)

    return graphs, np.array(fingerprints), np.array(labels), df.iloc[valid_indices].reset_index(drop=True)


def collate_fn(batch):
    """Custom collate for graph + fingerprint batches."""
    graphs = [item[0] for item in batch]
    fps = torch.stack([item[1] for item in batch])
    return Batch.from_data_list(graphs), fps


class SubsetDataset:
    """Wraps subset of graphs/fps for DataLoader."""

    def __init__(self, graphs, fingerprints, indices):
        self.graphs = [graphs[i] for i in indices]
        self.fps = [torch.tensor(fingerprints[i], dtype=torch.float) for i in indices]

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx], self.fps[idx]


# =============================================================================
# Training
# =============================================================================

def train_and_evaluate(
    train_indices, test_indices, graphs, fingerprints, labels,
    seed, device, hidden_dim=128, num_layers=3, dropout=0.3,
    lr=5e-4, pos_weight=0.1, epochs=100, patience=20, batch_size=32
):
    """Train model on train_indices, evaluate on test_indices."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Split train into train/val (90/10)
    train_labels = labels[train_indices]
    n_val = max(int(len(train_indices) * 0.1), 1)

    # Stratified val split
    pos_idx = [i for i, idx in enumerate(train_indices) if labels[idx] == 1]
    neg_idx = [i for i, idx in enumerate(train_indices) if labels[idx] == 0]
    np.random.shuffle(pos_idx)
    np.random.shuffle(neg_idx)

    n_val_pos = max(int(n_val * len(pos_idx) / len(train_indices)), 1)
    n_val_neg = max(int(n_val * len(neg_idx) / len(train_indices)), 1)

    val_local_idx = pos_idx[:n_val_pos] + neg_idx[:n_val_neg]
    train_local_idx = pos_idx[n_val_pos:] + neg_idx[n_val_neg:]

    actual_train_idx = [train_indices[i] for i in train_local_idx]
    actual_val_idx = [train_indices[i] for i in val_local_idx]

    train_dataset = SubsetDataset(graphs, fingerprints, actual_train_idx)
    val_dataset = SubsetDataset(graphs, fingerprints, actual_val_idx)
    test_dataset = SubsetDataset(graphs, fingerprints, test_indices)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, drop_last=len(train_dataset) > batch_size
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=max(len(val_dataset), 1), collate_fn=collate_fn
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=max(len(test_dataset), 1), collate_fn=collate_fn
    )

    model = HybridGNNFP(
        hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout
    ).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]).to(device))
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_auc = 0
    best_state = None
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        # Train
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

        # Validate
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

    # Evaluate on test fold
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

    # Metrics
    try:
        roc_auc = roc_auc_score(test_labels_arr, test_probs)
    except ValueError:
        roc_auc = 0.5
    try:
        pr_auc = average_precision_score(test_labels_arr, test_probs)
    except ValueError:
        pr_auc = 0.0

    # Optimal threshold
    best_threshold = 0.5
    best_ba = 0
    for t in np.arange(0.1, 0.95, 0.05):
        preds = (test_probs >= t).astype(int)
        ba = balanced_accuracy_score(test_labels_arr, preds)
        if ba > best_ba:
            best_ba = ba
            best_threshold = t

    test_preds = (test_probs >= best_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(test_labels_arr, test_preds).ravel()

    return {
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'f1': f1_score(test_labels_arr, test_preds),
        'balanced_accuracy': best_ba,
        'sensitivity': tp / (tp + fn) if (tp + fn) > 0 else 0,
        'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
        'mcc': matthews_corrcoef(test_labels_arr, test_preds),
        'threshold': best_threshold,
        'confusion_matrix': {'TP': int(tp), 'TN': int(tn), 'FP': int(fp), 'FN': int(fn)},
        'n_test': len(test_indices),
        'n_test_pos': int(test_labels_arr.sum()),
        'n_test_neg': int((1 - test_labels_arr).sum()),
        'val_auc': best_val_auc,
    }


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='PediaTox 5-Fold Cross-Validation')
    parser.add_argument('--n_folds', type=int, default=5, help='Number of CV folds')
    parser.add_argument('--seeds_per_fold', type=int, default=3, help='Seeds to train per fold')
    parser.add_argument('--data_dir', type=str, default='data/processed')
    parser.add_argument('--save_dir', type=str, default='results/kfold')
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--pos_weight', type=float, default=0.1)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=32)
    args = parser.parse_args()

    # Device
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')

    print("=" * 70)
    print("PediaTox 5-Fold Stratified Cross-Validation")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Folds: {args.n_folds}, Seeds per fold: {args.seeds_per_fold}")
    print()

    # Load all data
    featurizer = MoleculeFeaturizer()
    graphs, fingerprints, labels, df = load_all_data(args.data_dir, featurizer)
    print(f"\nValid molecules: {len(graphs)}")

    # Cross-validation
    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=42)
    seeds = [42, 123, 456, 789, 999][:args.seeds_per_fold]

    all_fold_results = []

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        print(f"\n{'=' * 50}")
        print(f"FOLD {fold_idx + 1}/{args.n_folds}")
        print(f"{'=' * 50}")
        print(f"  Train: {len(train_idx)} ({labels[train_idx].sum():.0f} toxic, "
              f"{(1-labels[train_idx]).sum():.0f} non-toxic)")
        print(f"  Test:  {len(test_idx)} ({labels[test_idx].sum():.0f} toxic, "
              f"{(1-labels[test_idx]).sum():.0f} non-toxic)")

        fold_seed_results = []
        for seed in seeds:
            print(f"\n  Seed {seed}...")
            result = train_and_evaluate(
                train_idx, test_idx, graphs, fingerprints, labels,
                seed=seed, device=device,
                hidden_dim=args.hidden_dim, num_layers=args.num_layers,
                dropout=args.dropout, lr=args.lr, pos_weight=args.pos_weight,
                epochs=args.epochs, patience=args.patience, batch_size=args.batch_size
            )
            fold_seed_results.append(result)
            print(f"    ROC-AUC: {result['roc_auc']:.4f} | Bal Acc: {result['balanced_accuracy']:.4f} | "
                  f"Sens: {result['sensitivity']:.3f} | Spec: {result['specificity']:.3f}")

        # Average across seeds for this fold
        fold_mean = {
            'fold': fold_idx + 1,
            'mean_roc_auc': np.mean([r['roc_auc'] for r in fold_seed_results]),
            'std_roc_auc': np.std([r['roc_auc'] for r in fold_seed_results]),
            'mean_pr_auc': np.mean([r['pr_auc'] for r in fold_seed_results]),
            'mean_f1': np.mean([r['f1'] for r in fold_seed_results]),
            'mean_balanced_accuracy': np.mean([r['balanced_accuracy'] for r in fold_seed_results]),
            'mean_sensitivity': np.mean([r['sensitivity'] for r in fold_seed_results]),
            'mean_specificity': np.mean([r['specificity'] for r in fold_seed_results]),
            'mean_mcc': np.mean([r['mcc'] for r in fold_seed_results]),
            'n_test': fold_seed_results[0]['n_test'],
            'per_seed_results': fold_seed_results,
        }
        all_fold_results.append(fold_mean)

        print(f"\n  Fold {fold_idx + 1} Mean: ROC-AUC = {fold_mean['mean_roc_auc']:.4f} "
              f"+/- {fold_mean['std_roc_auc']:.4f}")

    # Grand summary
    grand_aucs = [f['mean_roc_auc'] for f in all_fold_results]
    grand_mean_auc = np.mean(grand_aucs)
    grand_std_auc = np.std(grand_aucs)

    print("\n" + "=" * 70)
    print("GRAND SUMMARY")
    print("=" * 70)
    print(f"\n5-Fold CV ROC-AUC: {grand_mean_auc:.4f} +/- {grand_std_auc:.4f}")
    print(f"  Per-fold: {[f'{a:.4f}' for a in grand_aucs]}")
    print(f"\nMean PR-AUC:           {np.mean([f['mean_pr_auc'] for f in all_fold_results]):.4f}")
    print(f"Mean F1:               {np.mean([f['mean_f1'] for f in all_fold_results]):.4f}")
    print(f"Mean Balanced Acc:     {np.mean([f['mean_balanced_accuracy'] for f in all_fold_results]):.4f}")
    print(f"Mean Sensitivity:      {np.mean([f['mean_sensitivity'] for f in all_fold_results]):.4f}")
    print(f"Mean Specificity:      {np.mean([f['mean_specificity'] for f in all_fold_results]):.4f}")
    print(f"Mean MCC:              {np.mean([f['mean_mcc'] for f in all_fold_results]):.4f}")

    print(f"\nPrevious single-split: 0.745 ROC-AUC")
    print(f"CV estimate:           {grand_mean_auc:.3f} +/- {grand_std_auc:.3f}")
    delta = grand_mean_auc - 0.745
    print(f"Delta:                 {'+' if delta >= 0 else ''}{delta:.3f}")

    # Save results
    os.makedirs(args.save_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    summary = {
        'experiment': 'kfold_cross_validation',
        'n_folds': args.n_folds,
        'seeds_per_fold': args.seeds_per_fold,
        'hyperparameters': {
            'hidden_dim': args.hidden_dim,
            'num_layers': args.num_layers,
            'dropout': args.dropout,
            'lr': args.lr,
            'pos_weight': args.pos_weight,
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'patience': args.patience,
        },
        'grand_summary': {
            'mean_roc_auc': grand_mean_auc,
            'std_roc_auc': grand_std_auc,
            'per_fold_auc': grand_aucs,
            'mean_pr_auc': float(np.mean([f['mean_pr_auc'] for f in all_fold_results])),
            'mean_f1': float(np.mean([f['mean_f1'] for f in all_fold_results])),
            'mean_balanced_accuracy': float(np.mean([f['mean_balanced_accuracy'] for f in all_fold_results])),
            'mean_sensitivity': float(np.mean([f['mean_sensitivity'] for f in all_fold_results])),
            'mean_specificity': float(np.mean([f['mean_specificity'] for f in all_fold_results])),
            'mean_mcc': float(np.mean([f['mean_mcc'] for f in all_fold_results])),
        },
        'per_fold_results': all_fold_results,
        'comparison': {
            'previous_single_split_auc': 0.745,
            'cv_mean_auc': grand_mean_auc,
            'delta': delta,
        },
        'timestamp': timestamp,
    }

    results_path = os.path.join(args.save_dir, f'kfold_results_{timestamp}.json')
    with open(results_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\nResults saved to {results_path}")


if __name__ == '__main__':
    main()
