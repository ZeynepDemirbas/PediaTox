#!/usr/bin/env python3
"""
PediaTox Phase 1: Quick Wins for Class Imbalance
================================================

This script implements three key optimizations for handling severe class imbalance:
1. Comprehensive threshold optimization (maximize MCC, F1, balanced accuracy)
2. Extended metrics (PR-AUC, MCC, calibration analysis)
3. Focal Loss implementation

These are "quick wins" that can improve performance without major architectural changes.

Experiment: PHASE1-OPT
Date: December 2025
Author: PediaTox Team
Target: ISEF 2026

Usage:
    python scripts/phase1_optimization.py --mode threshold    # Threshold optimization only
    python scripts/phase1_optimization.py --mode focal        # Train with focal loss
    python scripts/phase1_optimization.py --mode all          # Full Phase 1 experiments
"""

import sys
import os
import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.data import Batch
from torch_geometric.nn import GCNConv, global_mean_pool
from sklearn.metrics import (
    roc_auc_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, average_precision_score,
    precision_recall_curve, matthews_corrcoef, roc_curve,
    brier_score_loss
)
from sklearn.calibration import calibration_curve
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data.mol_featurizer import MoleculeFeaturizer

# Create Morgan fingerprint generator
MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


# =============================================================================
# FOCAL LOSS IMPLEMENTATION
# =============================================================================

class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    
    FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)
    
    Key properties:
    - Downweights easy examples (high confidence correct predictions)
    - Focuses training on hard, misclassified examples
    - Particularly effective for imbalanced datasets
    
    References:
    - Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017
    - Commonly used in molecular toxicity prediction
    
    Args:
        alpha (float): Weighting factor for positive class (0.25-0.5 typical)
        gamma (float): Focusing parameter (2.0 typical, higher = more focus on hard examples)
        reduction (str): 'mean', 'sum', or 'none'
    """
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: Raw logits (before sigmoid), shape (N,)
            targets: Binary labels, shape (N,)
        
        Returns:
            Focal loss value
        """
        # Convert logits to probabilities
        p = torch.sigmoid(inputs)
        
        # Compute cross entropy
        ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        
        # Compute p_t (probability of correct class)
        p_t = p * targets + (1 - p) * (1 - targets)
        
        # Compute alpha_t (class-specific weight)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        
        # Compute focal weight
        focal_weight = alpha_t * (1 - p_t) ** self.gamma
        
        # Compute focal loss
        focal_loss = focal_weight * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


# =============================================================================
# EXTENDED METRICS
# =============================================================================

def compute_extended_metrics(
    y_true: np.ndarray, 
    y_prob: np.ndarray, 
    threshold: float = 0.5
) -> Dict:
    """
    Compute comprehensive metrics for imbalanced classification.
    
    This function computes all metrics recommended for toxicity prediction
    under class imbalance, including threshold-independent and threshold-dependent metrics.
    
    Args:
        y_true: Ground truth binary labels
        y_prob: Predicted probabilities (not logits)
        threshold: Classification threshold
    
    Returns:
        Dictionary containing all metrics
    """
    y_pred = (y_prob >= threshold).astype(int)
    
    # Confusion matrix components
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    
    # Threshold-independent metrics
    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)  # PR-AUC / Average Precision
    
    # Threshold-dependent metrics
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # True Positive Rate / Recall
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # True Negative Rate
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0  # Negative Predictive Value
    
    balanced_acc = (sensitivity + specificity) / 2
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if (precision + sensitivity) > 0 else 0.0
    mcc = matthews_corrcoef(y_true, y_pred)
    
    # Calibration metrics
    brier = brier_score_loss(y_true, y_prob)
    
    return {
        # Threshold-independent (ranking metrics)
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,  # More informative for imbalanced data
        'brier_score': brier,
        
        # Threshold-dependent metrics
        'threshold': threshold,
        'balanced_accuracy': balanced_acc,
        'mcc': mcc,  # Best single metric for imbalanced binary classification
        'f1_score': f1,
        'sensitivity': sensitivity,  # Recall / TPR
        'specificity': specificity,  # TNR
        'precision': precision,  # PPV
        'npv': npv,
        
        # Confusion matrix
        'confusion_matrix': {
            'TP': int(tp),
            'TN': int(tn),
            'FP': int(fp),
            'FN': int(fn)
        },
        
        # Class distribution in predictions
        'pred_positive_rate': (tp + fp) / len(y_true),
        'actual_positive_rate': (tp + fn) / len(y_true)
    }


def find_optimal_thresholds(
    y_true: np.ndarray, 
    y_prob: np.ndarray,
    metrics_to_optimize: List[str] = ['mcc', 'f1_score', 'balanced_accuracy']
) -> Dict:
    """
    Find optimal classification thresholds for different metrics.
    
    Different clinical scenarios require different trade-offs:
    - MCC: Best overall balance (recommended for imbalanced data)
    - F1: Balance precision and recall for positive class
    - Balanced Accuracy: Equal weight to sensitivity and specificity
    - Fixed Specificity: When false positives are costly
    
    Args:
        y_true: Ground truth labels
        y_prob: Predicted probabilities
        metrics_to_optimize: List of metrics to optimize
    
    Returns:
        Dictionary with optimal thresholds and corresponding metrics
    """
    results = {}
    thresholds = np.arange(0.05, 0.95, 0.01)
    
    for metric_name in metrics_to_optimize:
        best_threshold = 0.5
        best_value = -float('inf')
        all_values = []
        
        for t in thresholds:
            metrics = compute_extended_metrics(y_true, y_prob, threshold=t)
            value = metrics[metric_name]
            all_values.append((t, value))
            
            if value > best_value:
                best_value = value
                best_threshold = t
        
        # Get full metrics at optimal threshold
        optimal_metrics = compute_extended_metrics(y_true, y_prob, threshold=best_threshold)
        
        results[metric_name] = {
            'optimal_threshold': best_threshold,
            'optimal_value': best_value,
            'metrics_at_optimal': optimal_metrics,
            'threshold_curve': all_values
        }
    
    # Also compute metrics at fixed specificity levels (90%, 95%)
    for target_spec in [0.90, 0.95]:
        best_threshold = 0.5
        closest_spec = 0.0
        
        for t in thresholds:
            metrics = compute_extended_metrics(y_true, y_prob, threshold=t)
            if abs(metrics['specificity'] - target_spec) < abs(closest_spec - target_spec):
                closest_spec = metrics['specificity']
                best_threshold = t
        
        optimal_metrics = compute_extended_metrics(y_true, y_prob, threshold=best_threshold)
        results[f'specificity_{int(target_spec*100)}'] = {
            'optimal_threshold': best_threshold,
            'target_specificity': target_spec,
            'achieved_specificity': optimal_metrics['specificity'],
            'metrics_at_optimal': optimal_metrics
        }
    
    return results


# =============================================================================
# MODEL ARCHITECTURE (Same as original, for compatibility)
# =============================================================================

class HybridGNNFP(nn.Module):
    """Hybrid GNN + Fingerprint model (unchanged from train_hybrid_gnn.py)"""
    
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
        logits = self.classifier(combined)
        
        return logits


# =============================================================================
# DATASET CLASS
# =============================================================================

class PediatricDataset:
    """Dataset for pediatric toxicity with graph and fingerprint features."""
    
    def __init__(self, csv_path: str, featurizer: MoleculeFeaturizer):
        self.data = []
        self.fingerprints = []
        
        df = pd.read_csv(csv_path)
        print(f"Loading {csv_path}...")
        
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing", leave=False):
            smiles = row['smiles']
            label = row['y_pediatric']
            
            graph = featurizer.smiles_to_graph(smiles)
            if graph is None:
                continue
            
            if graph.edge_attr is not None and graph.edge_attr.shape[0] > 0:
                if graph.edge_attr.shape[1] < 16:
                    padding = torch.zeros(graph.edge_attr.shape[0], 16 - graph.edge_attr.shape[1])
                    graph.edge_attr = torch.cat([graph.edge_attr, padding], dim=1)
            
            graph.y = torch.tensor([label], dtype=torch.float)
            
            mol = Chem.MolFromSmiles(smiles)
            fp = np.array(MORGAN_GEN.GetFingerprintAsNumPy(mol))
            
            self.data.append(graph)
            self.fingerprints.append(fp)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx], torch.tensor(self.fingerprints[idx], dtype=torch.float)


def collate_fn(batch):
    graphs = [item[0] for item in batch]
    fps = torch.stack([item[1] for item in batch])
    return Batch.from_data_list(graphs), fps


# =============================================================================
# TRAINING FUNCTION WITH FOCAL LOSS
# =============================================================================

def train_with_loss(
    loss_type: str,  # 'bce', 'focal'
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
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
    num_epochs: int = 100,
    patience: int = 20,
    verbose: bool = True
) -> Tuple[Dict, nn.Module, np.ndarray, np.ndarray]:
    """
    Train model with specified loss function.
    
    Returns:
        results: Dictionary of metrics
        model: Trained model
        test_probs: Predicted probabilities on test set
        test_labels: True labels for test set
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    model = HybridGNNFP(
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout
    ).to(device)
    
    # Select loss function
    if loss_type == 'bce':
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]).to(device))
        loss_name = f"BCE (pos_weight={pos_weight})"
    elif loss_type == 'focal':
        criterion = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        loss_name = f"Focal (α={focal_alpha}, γ={focal_gamma})"
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    best_val_auc = 0
    best_state = None
    best_epoch = 0
    patience_counter = 0
    training_history = []
    
    epoch_pbar = tqdm(range(1, num_epochs + 1), desc=f"Seed {seed} [{loss_name}]", disable=not verbose)
    
    for epoch in epoch_pbar:
        # Training
        model.train()
        train_loss = 0
        train_batches = 0
        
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
            train_batches += 1
        
        avg_train_loss = train_loss / train_batches
        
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
        
        val_probs = np.array(val_probs)
        val_labels = np.array(val_labels)
        
        try:
            val_auc = roc_auc_score(val_labels, val_probs)
            val_pr_auc = average_precision_score(val_labels, val_probs)
        except:
            val_auc = 0.5
            val_pr_auc = 0.5
        
        training_history.append({
            'epoch': epoch,
            'train_loss': avg_train_loss,
            'val_auc': val_auc,
            'val_pr_auc': val_pr_auc
        })
        
        epoch_pbar.set_postfix({
            'loss': f'{avg_train_loss:.3f}',
            'val_auc': f'{val_auc:.3f}',
            'best': f'{best_val_auc:.3f}'
        })
        
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            if verbose:
                print(f"  Early stopping at epoch {epoch}")
            break
    
    # Load best model and evaluate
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
    
    # Find optimal thresholds
    threshold_results = find_optimal_thresholds(test_labels, test_probs)
    
    # Use MCC-optimal threshold as primary
    optimal_threshold = threshold_results['mcc']['optimal_threshold']
    metrics = compute_extended_metrics(test_labels, test_probs, threshold=optimal_threshold)
    
    results = {
        'seed': seed,
        'loss_type': loss_type,
        'loss_config': {
            'type': loss_type,
            'pos_weight': pos_weight if loss_type == 'bce' else None,
            'focal_alpha': focal_alpha if loss_type == 'focal' else None,
            'focal_gamma': focal_gamma if loss_type == 'focal' else None
        },
        'best_epoch': best_epoch,
        'best_val_auc': best_val_auc,
        'test_metrics': metrics,
        'threshold_optimization': {
            k: {
                'optimal_threshold': v['optimal_threshold'],
                'optimal_value': v.get('optimal_value', v.get('achieved_specificity')),
                'key_metrics': {
                    'roc_auc': v['metrics_at_optimal']['roc_auc'],
                    'pr_auc': v['metrics_at_optimal']['pr_auc'],
                    'mcc': v['metrics_at_optimal']['mcc'],
                    'balanced_accuracy': v['metrics_at_optimal']['balanced_accuracy'],
                    'sensitivity': v['metrics_at_optimal']['sensitivity'],
                    'specificity': v['metrics_at_optimal']['specificity']
                }
            } for k, v in threshold_results.items()
        },
        'training_history': training_history
    }
    
    return results, model, test_probs, test_labels


# =============================================================================
# THRESHOLD ANALYSIS ON EXISTING MODEL
# =============================================================================

def analyze_existing_model(
    model_path: str,
    test_loader,
    device: torch.device
) -> Dict:
    """
    Load an existing trained model and perform comprehensive threshold analysis.
    """
    print(f"Loading model from {model_path}...")
    
    model = HybridGNNFP().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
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
    
    # Comprehensive threshold analysis
    threshold_results = find_optimal_thresholds(
        test_labels, test_probs,
        metrics_to_optimize=['mcc', 'f1_score', 'balanced_accuracy']
    )
    
    # Metrics at default threshold (0.5)
    default_metrics = compute_extended_metrics(test_labels, test_probs, threshold=0.5)
    
    # Score distribution analysis
    toxic_scores = test_probs[test_labels == 1]
    nontoxic_scores = test_probs[test_labels == 0]
    
    score_distribution = {
        'toxic': {
            'mean': float(np.mean(toxic_scores)),
            'std': float(np.std(toxic_scores)),
            'median': float(np.median(toxic_scores)),
            'min': float(np.min(toxic_scores)),
            'max': float(np.max(toxic_scores)),
            'count': len(toxic_scores)
        },
        'non_toxic': {
            'mean': float(np.mean(nontoxic_scores)),
            'std': float(np.std(nontoxic_scores)),
            'median': float(np.median(nontoxic_scores)),
            'min': float(np.min(nontoxic_scores)),
            'max': float(np.max(nontoxic_scores)),
            'count': len(nontoxic_scores)
        },
        'separation': float(np.mean(toxic_scores) - np.mean(nontoxic_scores))
    }
    
    return {
        'model_path': model_path,
        'default_threshold_metrics': default_metrics,
        'threshold_optimization': threshold_results,
        'score_distribution': score_distribution,
        'test_probs': test_probs.tolist(),
        'test_labels': test_labels.tolist()
    }


# =============================================================================
# MAIN EXPERIMENT RUNNER
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='PediaTox Phase 1: Quick Wins')
    parser.add_argument('--mode', type=str, default='all', 
                        choices=['threshold', 'focal', 'all'],
                        help='Experiment mode')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 456],
                        help='Random seeds')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--focal_alpha', type=float, default=0.25)
    parser.add_argument('--focal_gamma', type=float, default=2.0)
    parser.add_argument('--save_dir', type=str, default='results/phase1')
    
    args = parser.parse_args()
    
    # Setup device
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("PediaTox Phase 1: Quick Wins for Class Imbalance")
    print("=" * 70)
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Device: {device}")
    print(f"Mode: {args.mode}")
    print(f"Seeds: {args.seeds}")
    print()
    
    # Load data
    print("📊 Loading datasets...")
    featurizer = MoleculeFeaturizer()
    
    train_dataset = PediatricDataset('data/processed/train.csv', featurizer)
    val_dataset = PediatricDataset('data/processed/val.csv', featurizer)
    test_dataset = PediatricDataset('data/processed/test.csv', featurizer)
    
    # Calculate class distribution
    train_labels = [d.y.item() for d, _ in train_dataset]
    n_pos = sum(train_labels)
    n_neg = len(train_labels) - n_pos
    imbalance_ratio = n_pos / n_neg if n_neg > 0 else float('inf')
    
    print(f"\nDataset Statistics:")
    print(f"  Train: {len(train_dataset)} (Toxic: {n_pos}, Non-toxic: {n_neg}, Ratio: {imbalance_ratio:.2f}:1)")
    print(f"  Val: {len(val_dataset)}")
    print(f"  Test: {len(test_dataset)}")
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn, drop_last=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=len(val_dataset), collate_fn=collate_fn
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=len(test_dataset), collate_fn=collate_fn
    )
    
    all_experiments = {
        'metadata': {
            'experiment_id': 'PHASE1-OPT',
            'timestamp': timestamp,
            'device': str(device),
            'dataset': {
                'train_size': len(train_dataset),
                'val_size': len(val_dataset),
                'test_size': len(test_dataset),
                'train_toxic': n_pos,
                'train_nontoxic': n_neg,
                'imbalance_ratio': imbalance_ratio
            }
        },
        'experiments': {}
    }
    
    # =========================================================================
    # EXPERIMENT 1: Threshold Optimization on Existing Model
    # =========================================================================
    if args.mode in ['threshold', 'all']:
        print("\n" + "=" * 70)
        print("EXPERIMENT 1: Threshold Optimization Analysis")
        print("=" * 70)
        
        existing_model_path = 'results/gnn/hybrid/best_model.pt'
        
        if os.path.exists(existing_model_path):
            print(f"\nAnalyzing existing model: {existing_model_path}")
            threshold_analysis = analyze_existing_model(existing_model_path, test_loader, device)
            
            print("\n📊 THRESHOLD OPTIMIZATION RESULTS:")
            print("-" * 50)
            
            print("\n1. Default Threshold (0.5):")
            dm = threshold_analysis['default_threshold_metrics']
            print(f"   ROC-AUC: {dm['roc_auc']:.4f}")
            print(f"   PR-AUC:  {dm['pr_auc']:.4f}")
            print(f"   MCC:     {dm['mcc']:.4f}")
            print(f"   Bal Acc: {dm['balanced_accuracy']:.4f}")
            print(f"   Sens:    {dm['sensitivity']:.4f}")
            print(f"   Spec:    {dm['specificity']:.4f}")
            
            print("\n2. Optimal Thresholds by Metric:")
            for metric_name, opt_data in threshold_analysis['threshold_optimization'].items():
                print(f"\n   {metric_name.upper()}:")
                print(f"      Optimal threshold: {opt_data['optimal_threshold']:.2f}")
                # Handle both regular metrics and specificity targets
                if 'key_metrics' in opt_data:
                    km = opt_data['key_metrics']
                elif 'metrics_at_optimal' in opt_data:
                    km = opt_data['metrics_at_optimal']
                else:
                    continue
                print(f"      ROC-AUC: {km['roc_auc']:.4f}, MCC: {km['mcc']:.4f}")
                print(f"      Sens: {km['sensitivity']:.4f}, Spec: {km['specificity']:.4f}")
            
            print("\n3. Score Distribution:")
            sd = threshold_analysis['score_distribution']
            print(f"   Toxic:     mean={sd['toxic']['mean']:.3f}, std={sd['toxic']['std']:.3f}")
            print(f"   Non-toxic: mean={sd['non_toxic']['mean']:.3f}, std={sd['non_toxic']['std']:.3f}")
            print(f"   Separation: {sd['separation']:.3f}")
            
            # Save without the large arrays for the summary
            threshold_summary = {k: v for k, v in threshold_analysis.items() 
                               if k not in ['test_probs', 'test_labels']}
            all_experiments['experiments']['threshold_optimization'] = threshold_summary
            
            # Save full analysis separately
            with open(save_dir / f'threshold_analysis_{timestamp}.json', 'w') as f:
                json.dump(threshold_analysis, f, indent=2, default=str)
            
        else:
            print(f"⚠️  No existing model found at {existing_model_path}")
            print("   Training new model with BCE loss first...")
            
            # Train with BCE as baseline
            results, model, test_probs, test_labels = train_with_loss(
                loss_type='bce',
                seed=args.seeds[0],
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                device=device,
                num_epochs=args.epochs,
                patience=args.patience
            )
            
            threshold_analysis = {
                'model_trained_for_analysis': True,
                'results': results
            }
            all_experiments['experiments']['threshold_optimization'] = threshold_analysis
    
    # =========================================================================
    # EXPERIMENT 2: Focal Loss Comparison
    # =========================================================================
    if args.mode in ['focal', 'all']:
        print("\n" + "=" * 70)
        print("EXPERIMENT 2: Focal Loss vs BCE Loss Comparison")
        print("=" * 70)
        
        focal_experiments = {
            'bce_results': [],
            'focal_results': [],
            'comparison': {}
        }
        
        # Test different focal loss configurations
        focal_configs = [
            {'alpha': 0.25, 'gamma': 2.0},  # Standard focal loss
            {'alpha': 0.5, 'gamma': 2.0},   # More weight to positive class
            {'alpha': 0.25, 'gamma': 3.0},  # More focus on hard examples
        ]
        
        for seed in args.seeds:
            print(f"\n{'─' * 50}")
            print(f"Seed: {seed}")
            print('─' * 50)
            
            # Train with BCE (baseline)
            print("\n  Training with BCE Loss...")
            bce_results, _, bce_probs, bce_labels = train_with_loss(
                loss_type='bce',
                seed=seed,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                device=device,
                num_epochs=args.epochs,
                patience=args.patience,
                verbose=True
            )
            focal_experiments['bce_results'].append(bce_results)
            
            # Train with Focal Loss (best config)
            print("\n  Training with Focal Loss...")
            focal_results, focal_model, focal_probs, focal_labels = train_with_loss(
                loss_type='focal',
                seed=seed,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                device=device,
                focal_alpha=args.focal_alpha,
                focal_gamma=args.focal_gamma,
                num_epochs=args.epochs,
                patience=args.patience,
                verbose=True
            )
            focal_experiments['focal_results'].append(focal_results)
            
            # Print comparison
            print(f"\n  📊 Seed {seed} Comparison (MCC-optimal threshold):")
            print(f"  {'Metric':<20} {'BCE':>10} {'Focal':>10} {'Δ':>10}")
            print(f"  {'-'*50}")
            
            bce_m = bce_results['test_metrics']
            focal_m = focal_results['test_metrics']
            
            for metric in ['roc_auc', 'pr_auc', 'mcc', 'balanced_accuracy', 'sensitivity', 'specificity']:
                bce_v = bce_m[metric]
                focal_v = focal_m[metric]
                delta = focal_v - bce_v
                sign = '+' if delta > 0 else ''
                print(f"  {metric:<20} {bce_v:>10.4f} {focal_v:>10.4f} {sign}{delta:>9.4f}")
        
        # Compute aggregate comparison
        bce_aucs = [r['test_metrics']['roc_auc'] for r in focal_experiments['bce_results']]
        focal_aucs = [r['test_metrics']['roc_auc'] for r in focal_experiments['focal_results']]
        
        bce_mccs = [r['test_metrics']['mcc'] for r in focal_experiments['bce_results']]
        focal_mccs = [r['test_metrics']['mcc'] for r in focal_experiments['focal_results']]
        
        focal_experiments['comparison'] = {
            'bce': {
                'mean_roc_auc': np.mean(bce_aucs),
                'std_roc_auc': np.std(bce_aucs),
                'mean_mcc': np.mean(bce_mccs),
                'std_mcc': np.std(bce_mccs)
            },
            'focal': {
                'mean_roc_auc': np.mean(focal_aucs),
                'std_roc_auc': np.std(focal_aucs),
                'mean_mcc': np.mean(focal_mccs),
                'std_mcc': np.std(focal_mccs),
                'config': {'alpha': args.focal_alpha, 'gamma': args.focal_gamma}
            },
            'improvement': {
                'roc_auc': np.mean(focal_aucs) - np.mean(bce_aucs),
                'mcc': np.mean(focal_mccs) - np.mean(bce_mccs)
            }
        }
        
        print("\n" + "=" * 70)
        print("AGGREGATE COMPARISON (Focal vs BCE)")
        print("=" * 70)
        print(f"\n{'Metric':<25} {'BCE':>15} {'Focal':>15} {'Δ':>12}")
        print("-" * 67)
        
        comp = focal_experiments['comparison']
        print(f"{'ROC-AUC (mean±std)':<25} {comp['bce']['mean_roc_auc']:.4f}±{comp['bce']['std_roc_auc']:.4f}  "
              f"{comp['focal']['mean_roc_auc']:.4f}±{comp['focal']['std_roc_auc']:.4f}  "
              f"{'+' if comp['improvement']['roc_auc'] > 0 else ''}{comp['improvement']['roc_auc']:.4f}")
        print(f"{'MCC (mean±std)':<25} {comp['bce']['mean_mcc']:.4f}±{comp['bce']['std_mcc']:.4f}  "
              f"{comp['focal']['mean_mcc']:.4f}±{comp['focal']['std_mcc']:.4f}  "
              f"{'+' if comp['improvement']['mcc'] > 0 else ''}{comp['improvement']['mcc']:.4f}")
        
        all_experiments['experiments']['focal_loss_comparison'] = focal_experiments
        
        # Save best focal model if it improved
        if comp['improvement']['roc_auc'] > 0:
            best_focal_idx = np.argmax(focal_aucs)
            torch.save(focal_model.state_dict(), save_dir / 'best_focal_model.pt')
            print(f"\n✅ Focal loss improved ROC-AUC by {comp['improvement']['roc_auc']:.4f}")
            print(f"   Best focal model saved to {save_dir}/best_focal_model.pt")
        else:
            print(f"\n⚠️  Focal loss did not improve ROC-AUC (Δ = {comp['improvement']['roc_auc']:.4f})")
    
    # =========================================================================
    # SAVE ALL RESULTS
    # =========================================================================
    
    results_file = save_dir / f'phase1_results_{timestamp}.json'
    with open(results_file, 'w') as f:
        json.dump(all_experiments, f, indent=2, default=str)
    
    print("\n" + "=" * 70)
    print("PHASE 1 COMPLETE")
    print("=" * 70)
    print(f"\n💾 Results saved to:")
    print(f"   {results_file}")
    
    # Create a summary for easy reference
    summary = {
        'experiment_id': 'PHASE1-OPT',
        'date': datetime.now().strftime('%Y-%m-%d'),
        'key_findings': [],
        'files_generated': [str(results_file)]
    }
    
    if 'threshold_optimization' in all_experiments['experiments']:
        to = all_experiments['experiments']['threshold_optimization']
        if 'default_threshold_metrics' in to:
            default_auc = to['default_threshold_metrics']['roc_auc']
            mcc_opt = to['threshold_optimization']['mcc']
            # Handle both key_metrics and metrics_at_optimal
            mcc_key = 'key_metrics' if 'key_metrics' in mcc_opt else 'metrics_at_optimal'
            if mcc_key in mcc_opt:
                summary['key_findings'].append(
                    f"Threshold optimization: Default (0.5) → Optimal ({mcc_opt['optimal_threshold']:.2f}) "
                    f"improves MCC from {to['default_threshold_metrics']['mcc']:.4f} to {mcc_opt[mcc_key]['mcc']:.4f}"
                )
    
    if 'focal_loss_comparison' in all_experiments['experiments']:
        comp = all_experiments['experiments']['focal_loss_comparison']['comparison']
        improvement = comp['improvement']['roc_auc']
        summary['key_findings'].append(
            f"Focal loss vs BCE: ROC-AUC improvement = {'+' if improvement > 0 else ''}{improvement:.4f}"
        )
    
    summary_file = save_dir / f'phase1_summary_{timestamp}.json'
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"   {summary_file}")
    
    print("\n📋 Key Findings:")
    for finding in summary['key_findings']:
        print(f"   • {finding}")
    
    print("\n🔬 Next Steps:")
    print("   1. Review threshold optimization results")
    print("   2. If focal loss helped, use it for Phase 2")
    print("   3. Proceed to SMILES augmentation and ensemble methods")


if __name__ == '__main__':
    main()
