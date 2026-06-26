"""
PediaTox GNN Training Script
Train and evaluate GNN models for pediatric drug toxicity prediction.
"""

import os
import sys
import json
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
from torch_geometric.data import Data, DataLoader
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, roc_auc_score,
    f1_score, precision_score, recall_score, confusion_matrix,
    average_precision_score
)
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.gnn import get_model, PediaToxGNN
from src.data.mol_featurizer import MoleculeFeaturizer


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    Reduces loss for well-classified examples, focuses on hard cases.
    """
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        ce_loss = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        
        p_t = probs * targets + (1 - probs) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_weight = alpha_t * (1 - p_t) ** self.gamma
        
        return (focal_weight * ce_loss).mean()


class WeightedBCELoss(nn.Module):
    """Weighted Binary Cross Entropy for class imbalance."""
    def __init__(self, pos_weight: float = 1.0):
        super().__init__()
        self.pos_weight = torch.tensor([pos_weight])
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        self.pos_weight = self.pos_weight.to(logits.device)
        return nn.functional.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight
        )


class PediatricToxDataset:
    """Dataset class for pediatric toxicity data."""
    
    def __init__(self, csv_path: str, featurizer: MoleculeFeaturizer = None):
        self.df = pd.read_csv(csv_path)
        self.featurizer = featurizer or MoleculeFeaturizer()
        self.expected_edge_dim = 16  # Fixed edge feature dimension
        self.data_list = self._process()
    
    def _process(self):
        data_list = []
        for _, row in tqdm(self.df.iterrows(), total=len(self.df), desc="Processing molecules"):
            smiles = row['smiles']
            label = row['y_pediatric']
            
            # Convert to PyG Data
            pyg_data = self.featurizer.smiles_to_graph(smiles)
            if pyg_data is not None:
                # Ensure consistent edge_attr dimensions
                if pyg_data.edge_attr is not None and pyg_data.edge_attr.shape[0] > 0:
                    current_dim = pyg_data.edge_attr.shape[1]
                    if current_dim < self.expected_edge_dim:
                        # Pad with zeros
                        padding = torch.zeros(
                            pyg_data.edge_attr.shape[0], 
                            self.expected_edge_dim - current_dim
                        )
                        pyg_data.edge_attr = torch.cat([pyg_data.edge_attr, padding], dim=1)
                    elif current_dim > self.expected_edge_dim:
                        # Truncate
                        pyg_data.edge_attr = pyg_data.edge_attr[:, :self.expected_edge_dim]
                
                pyg_data.y = torch.tensor([label], dtype=torch.float)
                pyg_data.smiles = smiles
                data_list.append(pyg_data)
        
        return data_list
    
    def __len__(self):
        return len(self.data_list)
    
    def __getitem__(self, idx):
        return self.data_list[idx]


def train_epoch(model, loader, optimizer, criterion, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        
        logits = model(batch).squeeze(-1)
        loss = criterion(logits, batch.y)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item() * batch.num_graphs
        
        with torch.no_grad():
            preds = torch.sigmoid(logits).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(batch.y.cpu().numpy())
    
    avg_loss = total_loss / len(loader.dataset)
    
    # Compute metrics
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    try:
        auc = roc_auc_score(all_labels, all_preds)
    except:
        auc = 0.5
    
    return avg_loss, auc


@torch.no_grad()
def evaluate(model, loader, criterion, device, threshold=0.5):
    """Evaluate model on a dataset."""
    model.eval()
    total_loss = 0
    all_probs = []
    all_labels = []
    
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch).squeeze(-1)
        loss = criterion(logits, batch.y)
        
        total_loss += loss.item() * batch.num_graphs
        
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(batch.y.cpu().numpy())
    
    avg_loss = total_loss / len(loader.dataset)
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    all_preds = (all_probs >= threshold).astype(int)
    
    # Compute metrics
    metrics = {
        'loss': avg_loss,
        'accuracy': accuracy_score(all_labels, all_preds),
        'balanced_accuracy': balanced_accuracy_score(all_labels, all_preds),
        'f1_score': f1_score(all_labels, all_preds, zero_division=0),
        'precision': precision_score(all_labels, all_preds, zero_division=0),
        'recall': recall_score(all_labels, all_preds, zero_division=0),
    }
    
    try:
        metrics['roc_auc'] = roc_auc_score(all_labels, all_probs)
        metrics['pr_auc'] = average_precision_score(all_labels, all_probs)
    except:
        metrics['roc_auc'] = 0.5
        metrics['pr_auc'] = 0.5
    
    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(all_labels, all_preds).ravel()
    metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
    metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
    metrics['confusion_matrix'] = {'TP': int(tp), 'TN': int(tn), 'FP': int(fp), 'FN': int(fn)}
    
    return metrics, all_probs, all_labels


def find_optimal_threshold(probs, labels):
    """Find threshold that maximizes balanced accuracy."""
    best_threshold = 0.5
    best_ba = 0
    
    for t in np.arange(0.1, 0.9, 0.05):
        preds = (probs >= t).astype(int)
        ba = balanced_accuracy_score(labels, preds)
        if ba > best_ba:
            best_ba = ba
            best_threshold = t
    
    return best_threshold, best_ba


def train_model(
    model_type: str = 'GCN',
    hidden_dim: int = 128,
    num_gnn_layers: int = 3,
    num_mlp_layers: int = 2,
    pooling: str = 'mean',
    dropout: float = 0.3,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    num_epochs: int = 100,
    batch_size: int = 32,
    patience: int = 20,
    loss_type: str = 'focal',
    pos_weight: float = 0.1,  # For imbalanced data (more toxic samples)
    focal_alpha: float = 0.75,
    focal_gamma: float = 2.0,
    device: str = 'auto',
    save_dir: str = 'results/gnn'
):
    """
    Main training function.
    
    Returns:
        dict: Training results and metrics
    """
    # Setup device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    device = torch.device(device)
    print(f"Using device: {device}")
    
    # Load data
    print("\n📊 Loading datasets...")
    featurizer = MoleculeFeaturizer()
    
    train_dataset = PediatricToxDataset('data/processed/train.csv', featurizer)
    val_dataset = PediatricToxDataset('data/processed/val.csv', featurizer)
    test_dataset = PediatricToxDataset('data/processed/test.csv', featurizer)
    
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    
    # Get input dimensions from data
    sample = train_dataset[0]
    node_dim = sample.x.shape[1]
    edge_dim = sample.edge_attr.shape[1] if sample.edge_attr is not None else 0
    
    print(f"Node features: {node_dim}, Edge features: {edge_dim}")
    
    # Create model
    print(f"\n🏗️ Building {model_type} model...")
    model = get_model(
        model_type=model_type,
        node_dim=node_dim,
        edge_dim=edge_dim,
        hidden_dim=hidden_dim,
        num_gnn_layers=num_gnn_layers,
        num_mlp_layers=num_mlp_layers,
        pooling=pooling,
        dropout=dropout
    )
    model = model.to(device)
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,}")
    
    # Loss function
    if loss_type == 'focal':
        criterion = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
    elif loss_type == 'weighted_bce':
        criterion = WeightedBCELoss(pos_weight=pos_weight)
    else:
        criterion = nn.BCEWithLogitsLoss()
    
    # Optimizer and scheduler
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10)
    
    # Training loop
    print(f"\n🚀 Training for {num_epochs} epochs...")
    best_val_auc = 0
    best_epoch = 0
    epochs_without_improvement = 0
    history = {'train_loss': [], 'train_auc': [], 'val_loss': [], 'val_auc': []}
    
    for epoch in range(1, num_epochs + 1):
        # Train
        train_loss, train_auc = train_epoch(model, train_loader, optimizer, criterion, device)
        
        # Validate
        val_metrics, _, _ = evaluate(model, val_loader, criterion, device)
        val_auc = val_metrics['roc_auc']
        
        # Update scheduler
        scheduler.step(val_auc)
        
        # Track history
        history['train_loss'].append(train_loss)
        history['train_auc'].append(train_auc)
        history['val_loss'].append(val_metrics['loss'])
        history['val_auc'].append(val_auc)
        
        # Check for improvement
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            epochs_without_improvement = 0
            
            # Save best model
            os.makedirs(save_dir, exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_auc': val_auc,
            }, os.path.join(save_dir, 'best_model.pt'))
        else:
            epochs_without_improvement += 1
        
        # Log progress
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d} | Train Loss: {train_loss:.4f} | Train AUC: {train_auc:.3f} | "
                  f"Val Loss: {val_metrics['loss']:.4f} | Val AUC: {val_auc:.3f} | "
                  f"Best: {best_val_auc:.3f} (ep {best_epoch})")
        
        # Early stopping
        if epochs_without_improvement >= patience:
            print(f"\n⏹️ Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
            break
    
    # Load best model for evaluation
    print(f"\n📈 Loading best model from epoch {best_epoch}...")
    checkpoint = torch.load(os.path.join(save_dir, 'best_model.pt'))
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Final evaluation on validation set
    val_metrics, val_probs, val_labels = evaluate(model, val_loader, criterion, device)
    
    # Find optimal threshold
    optimal_threshold, _ = find_optimal_threshold(val_probs, val_labels)
    print(f"Optimal threshold: {optimal_threshold:.2f}")
    
    # Evaluate on test set with optimal threshold
    test_metrics, test_probs, test_labels = evaluate(model, test_loader, criterion, device, threshold=optimal_threshold)
    
    # Print results
    print("\n" + "=" * 60)
    print(f"🎯 FINAL TEST RESULTS ({model_type})")
    print("=" * 60)
    print(f"Threshold: {optimal_threshold:.2f}")
    print(f"ROC-AUC:          {test_metrics['roc_auc']:.4f}")
    print(f"PR-AUC:           {test_metrics['pr_auc']:.4f}")
    print(f"Balanced Acc:     {test_metrics['balanced_accuracy']:.4f}")
    print(f"F1-Score:         {test_metrics['f1_score']:.4f}")
    print(f"Sensitivity:      {test_metrics['sensitivity']:.4f}")
    print(f"Specificity:      {test_metrics['specificity']:.4f}")
    print(f"Confusion Matrix: {test_metrics['confusion_matrix']}")
    
    # Benchmark comparison
    print("\n📊 BENCHMARK COMPARISON")
    print("-" * 40)
    print(f"UniTox RF:        ROC-AUC = 0.76")
    print(f"UniTox ChemProp:  ROC-AUC = 0.80")
    print(f"Our Tuned RF:     ROC-AUC = 0.65")
    print(f"Our {model_type} GNN:    ROC-AUC = {test_metrics['roc_auc']:.2f}")
    
    if test_metrics['roc_auc'] > 0.65:
        improvement = test_metrics['roc_auc'] - 0.65
        print(f"✅ Improvement over RF baseline: +{improvement:.2f}")
    
    # Save results
    results = {
        'model_type': model_type,
        'hyperparameters': {
            'hidden_dim': hidden_dim,
            'num_gnn_layers': num_gnn_layers,
            'num_mlp_layers': num_mlp_layers,
            'pooling': pooling,
            'dropout': dropout,
            'learning_rate': learning_rate,
            'weight_decay': weight_decay,
            'loss_type': loss_type,
            'batch_size': batch_size
        },
        'training': {
            'best_epoch': best_epoch,
            'total_epochs': epoch,
            'num_parameters': num_params
        },
        'optimal_threshold': optimal_threshold,
        'test_metrics': test_metrics,
        'history': history,
        'comparison': {
            'unitox_rf_auc': 0.76,
            'unitox_chemprop_auc': 0.80,
            'our_rf_auc': 0.65,
            'our_gnn_auc': test_metrics['roc_auc'],
            'improvement_over_rf': test_metrics['roc_auc'] - 0.65
        },
        'timestamp': datetime.now().isoformat()
    }
    
    with open(os.path.join(save_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # Save predictions
    np.save(os.path.join(save_dir, 'test_probs.npy'), test_probs)
    np.save(os.path.join(save_dir, 'test_labels.npy'), test_labels)
    
    print(f"\n💾 Results saved to {save_dir}/")
    
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train PediaTox GNN')
    parser.add_argument('--model', type=str, default='GCN', choices=['GCN', 'GAT', 'SAGE', 'GIN', 'AttentiveFP'])
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--num_gnn_layers', type=int, default=3)
    parser.add_argument('--num_mlp_layers', type=int, default=2)
    parser.add_argument('--pooling', type=str, default='mean', choices=['mean', 'add', 'max'])
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--loss', type=str, default='focal', choices=['focal', 'weighted_bce', 'bce'])
    
    args = parser.parse_args()
    
    train_model(
        model_type=args.model,
        hidden_dim=args.hidden_dim,
        num_gnn_layers=args.num_gnn_layers,
        num_mlp_layers=args.num_mlp_layers,
        pooling=args.pooling,
        dropout=args.dropout,
        learning_rate=args.lr,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        loss_type=args.loss,
        save_dir=f'results/gnn/{args.model.lower()}'
    )
