#!/usr/bin/env python3
"""
PediaTox Transfer Learning - Phase 2: Fine-tuning on Pediatric Data
====================================================================
Fine-tunes the pre-trained UniTox encoder on pediatric toxicity data.

Transfer Learning Strategy:
- Load pre-trained GNN and FP encoders
- FREEZE first 2 GCN layers (retain general chemistry knowledge)
- THAW last GCN layer + classifier head
- Train with lower learning rate (1e-4) to prevent catastrophic forgetting

Also supports training from scratch for comparison (EXP-02).

Usage:
    # Fine-tune pre-trained model (TRANSFER)
    python scripts/finetune_pediatric.py --mode transfer
    
    # Train from scratch (SCRATCH) for comparison
    python scripts/finetune_pediatric.py --mode scratch
    
    # Run both for EXP-02
    python scripts/finetune_pediatric.py --mode both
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
from sklearn.metrics import (
    roc_auc_score, balanced_accuracy_score, confusion_matrix,
    precision_score, recall_score, f1_score
)
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

# Create Morgan fingerprint generator (new RDKit API)
MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.data.mol_featurizer import MoleculeFeaturizer


# =============================================================================
# MODEL ARCHITECTURE (Same as pretrain for compatibility)
# =============================================================================

class GNNEncoder(nn.Module):
    """Graph Neural Network Encoder (matches pretrain architecture)."""
    
    def __init__(self, node_dim: int = 170, hidden_dim: int = 128, num_layers: int = 3, dropout: float = 0.3):
        super().__init__()
        
        self.node_encoder = nn.Linear(node_dim, hidden_dim)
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
            x = x_new + x
        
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
        
        frozen_params = sum(1 for p in self.parameters() if not p.requires_grad)
        total_params = sum(1 for p in self.parameters())
        print(f"  Frozen: node_encoder + first {num_frozen} GCN layers ({frozen_params}/{total_params} param groups)")
    
    def unfreeze_all(self):
        """Unfreeze all layers."""
        for param in self.parameters():
            param.requires_grad = True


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


class PediatricToxicityModel(nn.Module):
    """
    Model for pediatric toxicity prediction (single task).
    Compatible with pre-trained encoder loading.
    """
    
    def __init__(self, node_dim: int = 170, hidden_dim: int = 128, fp_dim: int = 2048,
                 num_layers: int = 3, dropout: float = 0.3):
        super().__init__()
        
        self.gnn_encoder = GNNEncoder(node_dim, hidden_dim, num_layers, dropout)
        self.fp_encoder = FingerprintEncoder(fp_dim, hidden_dim, dropout)
        
        # Classifier head (will be randomly initialized for fine-tuning)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
        
        self.hidden_dim = hidden_dim
    
    def forward(self, data, fp):
        graph_emb = self.gnn_encoder(data)
        fp_emb = self.fp_encoder(fp)
        
        combined = torch.cat([graph_emb, fp_emb], dim=1)
        logits = self.classifier(combined)
        return logits
    
    def load_pretrained_encoders(self, checkpoint_path: str, freeze_gnn_layers: int = 2):
        """Load pre-trained encoder weights."""
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        encoder_state = checkpoint['encoder_state_dict']
        
        # Load GNN encoder
        self.gnn_encoder.load_state_dict(encoder_state['gnn_encoder'])
        print("  ✓ Loaded pre-trained GNN encoder")
        
        # Load FP encoder
        self.fp_encoder.load_state_dict(encoder_state['fp_encoder'])
        print("  ✓ Loaded pre-trained FP encoder")
        
        # Freeze early GNN layers
        if freeze_gnn_layers > 0:
            self.gnn_encoder.freeze_layers(freeze_gnn_layers)
        
        # Classifier head remains randomly initialized
        print("  ✓ Classifier head: randomly initialized (task-specific)")


# =============================================================================
# DATASET
# =============================================================================

class PediatricDataset:
    """Dataset for pediatric toxicity prediction."""
    
    def __init__(self, csv_path: str, featurizer: MoleculeFeaturizer):
        self.data = []
        self.fingerprints = []
        self.labels = []
        
        df = pd.read_csv(csv_path)
        
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Loading {Path(csv_path).name}"):
            smiles = row['smiles']
            label = row['y_pediatric']
            
            graph = featurizer.smiles_to_graph(smiles)
            if graph is None:
                continue
            
            # Fix edge_attr dimension
            if graph.edge_attr is not None and graph.edge_attr.shape[0] > 0:
                if graph.edge_attr.shape[1] < 16:
                    padding = torch.zeros(graph.edge_attr.shape[0], 16 - graph.edge_attr.shape[1])
                    graph.edge_attr = torch.cat([graph.edge_attr, padding], dim=1)
            
            mol = Chem.MolFromSmiles(smiles)
            fp = np.array(MORGAN_GEN.GetFingerprintAsNumPy(mol))
            
            self.data.append(graph)
            self.fingerprints.append(fp)
            self.labels.append(label)
        
        self.labels = np.array(self.labels)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return (
            self.data[idx],
            torch.tensor(self.fingerprints[idx], dtype=torch.float),
            torch.tensor([self.labels[idx]], dtype=torch.float),
        )


def collate_fn(batch):
    graphs = [item[0] for item in batch]
    fps = torch.stack([item[1] for item in batch])
    labels = torch.stack([item[2] for item in batch])
    return Batch.from_data_list(graphs), fps, labels


# =============================================================================
# TRAINING FUNCTIONS
# =============================================================================

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    
    for batch_data, batch_fp, batch_labels in loader:
        batch_data = batch_data.to(device)
        batch_fp = batch_fp.to(device)
        batch_labels = batch_labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(batch_data, batch_fp)
        loss = criterion(outputs, batch_labels)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(loader)


def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    
    all_preds = []
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for batch_data, batch_fp, batch_labels in loader:
            batch_data = batch_data.to(device)
            batch_fp = batch_fp.to(device)
            
            outputs = model(batch_data, batch_fp)
            probs = torch.sigmoid(outputs).cpu().numpy()
            
            all_probs.extend(probs.flatten())
            all_preds.extend((probs > threshold).astype(int).flatten())
            all_labels.extend(batch_labels.numpy().flatten())
    
    all_probs = np.array(all_probs)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # Metrics
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except:
        auc = 0.5
    
    ba = balanced_accuracy_score(all_labels, all_preds)
    
    tn, fp, fn, tp = confusion_matrix(all_labels, all_preds).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    return {
        'auc': auc,
        'balanced_accuracy': ba,
        'sensitivity': sens,
        'specificity': spec,
        'f1': f1_score(all_labels, all_preds, zero_division=0),
        'precision': precision_score(all_labels, all_preds, zero_division=0),
        'recall': recall_score(all_labels, all_preds, zero_division=0),
    }


def train_model(
    mode: str,  # 'transfer' or 'scratch'
    train_loader,
    val_loader,
    test_loader,
    device: torch.device,
    pretrained_path: str = None,
    hidden_dim: int = 128,
    num_layers: int = 3,
    dropout: float = 0.3,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    pos_weight: float = 0.1,
    num_epochs: int = 100,
    patience: int = 20,
    freeze_layers: int = 2,
    seed: int = 42,
):
    """Train model in either transfer or scratch mode."""
    
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    print(f"\n{'='*60}")
    print(f"Training Mode: {mode.upper()}")
    print(f"{'='*60}")
    
    # Create model
    model = PediatricToxicityModel(
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)
    
    # Load pre-trained weights if transfer mode
    if mode == 'transfer' and pretrained_path:
        print(f"\nLoading pre-trained weights from: {pretrained_path}")
        model.load_pretrained_encoders(pretrained_path, freeze_gnn_layers=freeze_layers)
    else:
        print("\nTraining from scratch (random initialization)")
    
    # Count trainable params
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {trainable:,} trainable / {total:,} total")
    
    # Loss and optimizer
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]).to(device))
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=weight_decay
    )
    
    # Training loop
    best_val_auc = 0
    best_state = None
    best_epoch = 0
    patience_counter = 0
    history = {'train_loss': [], 'val_auc': []}
    
    print(f"\nTraining (lr={lr}, patience={patience})...")
    
    for epoch in range(1, num_epochs + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, val_loader, device)
        
        history['train_loss'].append(train_loss)
        history['val_auc'].append(val_metrics['auc'])
        
        if val_metrics['auc'] > best_val_auc:
            best_val_auc = val_metrics['auc']
            best_epoch = epoch
            best_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
        
        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{num_epochs} | Loss: {train_loss:.4f} | "
                  f"Val AUC: {val_metrics['auc']:.4f} | BA: {val_metrics['balanced_accuracy']:.4f}")
        
        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch}")
            break
    
    # Load best model and evaluate on test set
    model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, device)
    
    print(f"\n{mode.upper()} Results:")
    print(f"  Best Val AUC: {best_val_auc:.4f} (epoch {best_epoch})")
    print(f"  Test ROC-AUC: {test_metrics['auc']:.4f}")
    print(f"  Test BA: {test_metrics['balanced_accuracy']:.4f}")
    print(f"  Test Sensitivity: {test_metrics['sensitivity']:.4f}")
    print(f"  Test Specificity: {test_metrics['specificity']:.4f}")
    
    return {
        'mode': mode,
        'best_val_auc': best_val_auc,
        'best_epoch': best_epoch,
        'test_metrics': test_metrics,
        'history': history,
        'model_state': best_state,
    }


def main():
    parser = argparse.ArgumentParser(description='Fine-tune on pediatric toxicity')
    parser.add_argument('--mode', type=str, default='both', choices=['transfer', 'scratch', 'both'],
                        help='Training mode: transfer, scratch, or both for comparison')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--patience', type=int, default=20, help='Early stopping patience')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--lr_scratch', type=float, default=5e-4, help='Learning rate for scratch (higher)')
    parser.add_argument('--hidden_dim', type=int, default=128, help='Hidden dimension')
    parser.add_argument('--freeze_layers', type=int, default=2, help='Number of GNN layers to freeze')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 456],
                        help='Random seeds for multiple runs')
    args = parser.parse_args()
    
    print("=" * 70)
    print("PediaTox Transfer Learning - Phase 2: Fine-tuning")
    print("=" * 70)
    print(f"\nMode: {args.mode}")
    print(f"Seeds: {args.seeds}")
    
    # Device
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Device: {device}")
    
    # Load datasets
    featurizer = MoleculeFeaturizer()
    
    train_dataset = PediatricDataset(str(PROJECT_ROOT / 'data' / 'processed' / 'train.csv'), featurizer)
    val_dataset = PediatricDataset(str(PROJECT_ROOT / 'data' / 'processed' / 'val.csv'), featurizer)
    test_dataset = PediatricDataset(str(PROJECT_ROOT / 'data' / 'processed' / 'test.csv'), featurizer)
    
    print(f"\nDataset sizes: Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset)}")
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    
    # Pre-trained model path
    pretrained_path = PROJECT_ROOT / 'results' / 'pretrained' / 'pretrained_model.pt'
    
    if args.mode in ['transfer', 'both'] and not pretrained_path.exists():
        print(f"\n⚠ Pre-trained model not found at {pretrained_path}")
        print("Run pretrain_unitox.py first!")
        return
    
    # Run experiments
    results = {'transfer': [], 'scratch': []}
    
    modes_to_run = ['transfer', 'scratch'] if args.mode == 'both' else [args.mode]
    
    for mode in modes_to_run:
        for seed in args.seeds:
            lr = args.lr if mode == 'transfer' else args.lr_scratch
            
            result = train_model(
                mode=mode,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                device=device,
                pretrained_path=str(pretrained_path) if mode == 'transfer' else None,
                hidden_dim=args.hidden_dim,
                lr=lr,
                num_epochs=args.epochs,
                patience=args.patience,
                freeze_layers=args.freeze_layers,
                seed=seed,
            )
            results[mode].append(result)
    
    # Summary
    print("\n" + "=" * 70)
    print("EXPERIMENT SUMMARY (EXP-02: Scratch vs Transfer)")
    print("=" * 70)
    
    for mode in modes_to_run:
        if results[mode]:
            aucs = [r['test_metrics']['auc'] for r in results[mode]]
            bas = [r['test_metrics']['balanced_accuracy'] for r in results[mode]]
            sens = [r['test_metrics']['sensitivity'] for r in results[mode]]
            specs = [r['test_metrics']['specificity'] for r in results[mode]]
            
            print(f"\n{mode.upper()} (n={len(aucs)} seeds):")
            print(f"  ROC-AUC:     {np.mean(aucs):.4f} ± {np.std(aucs):.4f} (best: {np.max(aucs):.4f})")
            print(f"  Bal Acc:     {np.mean(bas):.4f} ± {np.std(bas):.4f}")
            print(f"  Sensitivity: {np.mean(sens):.4f} ± {np.std(sens):.4f}")
            print(f"  Specificity: {np.mean(specs):.4f} ± {np.std(specs):.4f}")
    
    # Comparison
    if args.mode == 'both':
        transfer_aucs = [r['test_metrics']['auc'] for r in results['transfer']]
        scratch_aucs = [r['test_metrics']['auc'] for r in results['scratch']]
        
        improvement = np.mean(transfer_aucs) - np.mean(scratch_aucs)
        
        print(f"\n{'='*70}")
        print("EXP-02 CONCLUSION: Does Transfer Learning Help?")
        print(f"{'='*70}")
        print(f"\n  Transfer Mean AUC: {np.mean(transfer_aucs):.4f}")
        print(f"  Scratch Mean AUC:  {np.mean(scratch_aucs):.4f}")
        print(f"  Improvement:       {improvement:+.4f} ({improvement/np.mean(scratch_aucs)*100:+.1f}%)")
        
        if improvement > 0.02:
            print("\n  ✅ Transfer Learning HELPS! Pre-training on adult data improves pediatric prediction.")
        elif improvement > 0:
            print("\n  ✓ Marginal improvement. Transfer learning provides slight benefit.")
        else:
            print("\n  ⚠ No improvement. Dataset may be too small or domains too different.")
    
    # Save results
    save_dir = PROJECT_ROOT / 'results' / 'transfer_learning'
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Convert results for JSON serialization
    save_results = {}
    for mode in results:
        save_results[mode] = []
        for r in results[mode]:
            save_results[mode].append({
                'mode': r['mode'],
                'best_val_auc': r['best_val_auc'],
                'best_epoch': r['best_epoch'],
                'test_metrics': r['test_metrics'],
            })
    
    save_results['args'] = vars(args)
    save_results['timestamp'] = datetime.now().isoformat()
    
    with open(save_dir / 'finetune_results.json', 'w') as f:
        json.dump(save_results, f, indent=2)
    
    # Save best transfer model
    if results['transfer']:
        best_idx = np.argmax([r['test_metrics']['auc'] for r in results['transfer']])
        torch.save(results['transfer'][best_idx]['model_state'], save_dir / 'best_transfer_model.pt')
        print(f"\n✅ Results saved to: {save_dir}")
        print(f"   Best transfer model saved: best_transfer_model.pt")


if __name__ == '__main__':
    main()
