"""
PediaTox Baseline Models
=========================
Random Forest baseline using Morgan fingerprints for pediatric toxicity prediction.

This baseline replicates the UniTox RF approach and serves as the target to beat
with our GNN transfer learning approach.

"""

import logging
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import cross_val_score, StratifiedKFold

# RDKit imports
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.rdMolDescriptors import GetMorganFingerprintAsBitVect

logger = logging.getLogger(__name__)


# =============================================================================
# FINGERPRINT GENERATION
# =============================================================================

def smiles_to_morgan_fp(
    smiles: str,
    radius: int = 2,
    n_bits: int = 2048,
) -> Optional[np.ndarray]:
    """
    Convert SMILES to Morgan fingerprint.
    
    Args:
        smiles: SMILES string
        radius: Morgan fingerprint radius (default: 2 = ECFP4)
        n_bits: Number of bits in fingerprint
    
    Returns:
        Numpy array of fingerprint bits, or None if conversion fails
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        fp = GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
        return np.array(fp)
    except Exception as e:
        logger.warning(f"Failed to generate fingerprint for {smiles}: {e}")
        return None


def generate_fingerprints(
    smiles_list: List[str],
    radius: int = 2,
    n_bits: int = 2048,
) -> Tuple[np.ndarray, List[int]]:
    """
    Generate Morgan fingerprints for a list of SMILES.
    
    Args:
        smiles_list: List of SMILES strings
        radius: Morgan fingerprint radius
        n_bits: Number of bits
    
    Returns:
        Tuple of (fingerprint matrix, valid indices)
    """
    fingerprints = []
    valid_indices = []
    
    for i, smiles in enumerate(smiles_list):
        fp = smiles_to_morgan_fp(smiles, radius=radius, n_bits=n_bits)
        if fp is not None:
            fingerprints.append(fp)
            valid_indices.append(i)
    
    if fingerprints:
        return np.vstack(fingerprints), valid_indices
    else:
        return np.array([]), []


# =============================================================================
# EVALUATION METRICS
# =============================================================================

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute comprehensive evaluation metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities (optional)
    
    Returns:
        Dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
    }
    
    # Add AUC metrics if probabilities are provided
    if y_prob is not None and len(np.unique(y_true)) > 1:
        try:
            metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
            metrics['pr_auc'] = average_precision_score(y_true, y_prob)
        except Exception as e:
            logger.warning(f"Could not compute AUC metrics: {e}")
            metrics['roc_auc'] = 0.0
            metrics['pr_auc'] = 0.0
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        metrics['true_negatives'] = int(tn)
        metrics['false_positives'] = int(fp)
        metrics['false_negatives'] = int(fn)
        metrics['true_positives'] = int(tp)
        
        # Specificity (True Negative Rate)
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    return metrics


def print_metrics(metrics: Dict[str, float], title: str = "Metrics") -> None:
    """Pretty print metrics."""
    print(f"\n{'=' * 60}")
    print(f"{title}")
    print('=' * 60)
    
    print(f"\n📊 Classification Metrics:")
    print(f"   Accuracy:    {metrics.get('accuracy', 0):.4f}")
    print(f"   Precision:   {metrics.get('precision', 0):.4f}")
    print(f"   Recall:      {metrics.get('recall', 0):.4f}")
    print(f"   F1-Score:    {metrics.get('f1', 0):.4f}")
    
    if 'roc_auc' in metrics:
        print(f"\n📈 AUC Metrics:")
        print(f"   ROC-AUC:     {metrics.get('roc_auc', 0):.4f}")
        print(f"   PR-AUC:      {metrics.get('pr_auc', 0):.4f}")
    
    if 'true_positives' in metrics:
        print(f"\n📋 Confusion Matrix:")
        print(f"   TP: {metrics['true_positives']:>4}  |  FP: {metrics['false_positives']:>4}")
        print(f"   FN: {metrics['false_negatives']:>4}  |  TN: {metrics['true_negatives']:>4}")
        print(f"   Specificity: {metrics.get('specificity', 0):.4f}")


# =============================================================================
# RANDOM FOREST BASELINE
# =============================================================================

class RandomForestBaseline:
    """
    Random Forest baseline model using Morgan fingerprints.
    
    This replicates the UniTox baseline approach for comparison.
    """
    
    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        class_weight: str = 'balanced',
        random_state: int = 42,
        fp_radius: int = 2,
        fp_bits: int = 2048,
    ):
        """
        Initialize Random Forest baseline.
        
        Args:
            n_estimators: Number of trees
            max_depth: Maximum tree depth (None = unlimited)
            min_samples_split: Min samples to split node
            min_samples_leaf: Min samples in leaf
            class_weight: 'balanced' to handle class imbalance
            random_state: Random seed
            fp_radius: Morgan fingerprint radius
            fp_bits: Number of fingerprint bits
        """
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=-1,  # Use all cores
        )
        
        self.fp_radius = fp_radius
        self.fp_bits = fp_bits
        self.is_fitted = False
        
        logger.info(f"RandomForestBaseline initialized: {n_estimators} trees, "
                   f"ECFP{2*fp_radius} ({fp_bits} bits), class_weight={class_weight}")
    
    def fit(
        self,
        X_smiles: List[str],
        y: np.ndarray,
    ) -> 'RandomForestBaseline':
        """
        Fit the model on training data.
        
        Args:
            X_smiles: List of SMILES strings
            y: Labels array
        
        Returns:
            self
        """
        # Generate fingerprints
        X_fp, valid_idx = generate_fingerprints(
            X_smiles, 
            radius=self.fp_radius, 
            n_bits=self.fp_bits
        )
        
        if len(valid_idx) == 0:
            raise ValueError("No valid fingerprints generated")
        
        y_valid = y[valid_idx]
        
        logger.info(f"Training on {len(valid_idx)} molecules "
                   f"(positive: {sum(y_valid)}, negative: {len(y_valid) - sum(y_valid)})")
        
        # Fit model
        self.model.fit(X_fp, y_valid)
        self.is_fitted = True
        
        return self
    
    def predict(self, X_smiles: List[str]) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        """
        Predict on new data.
        
        Args:
            X_smiles: List of SMILES strings
        
        Returns:
            Tuple of (predictions, probabilities, valid_indices)
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before prediction")
        
        X_fp, valid_idx = generate_fingerprints(
            X_smiles,
            radius=self.fp_radius,
            n_bits=self.fp_bits
        )
        
        if len(valid_idx) == 0:
            return np.array([]), np.array([]), []
        
        y_pred = self.model.predict(X_fp)
        y_prob = self.model.predict_proba(X_fp)[:, 1]  # Probability of positive class
        
        return y_pred, y_prob, valid_idx
    
    def evaluate(
        self,
        X_smiles: List[str],
        y_true: np.ndarray,
    ) -> Dict[str, float]:
        """
        Evaluate model on test data.
        
        Args:
            X_smiles: List of SMILES strings
            y_true: True labels
        
        Returns:
            Dictionary of metrics
        """
        y_pred, y_prob, valid_idx = self.predict(X_smiles)
        
        if len(valid_idx) == 0:
            logger.warning("No valid predictions")
            return {}
        
        y_true_valid = y_true[valid_idx]
        
        return compute_metrics(y_true_valid, y_pred, y_prob)
    
    def cross_validate(
        self,
        X_smiles: List[str],
        y: np.ndarray,
        n_folds: int = 5,
    ) -> Dict[str, float]:
        """
        Perform cross-validation.
        
        Args:
            X_smiles: List of SMILES strings
            y: Labels
            n_folds: Number of CV folds
        
        Returns:
            Dictionary with mean and std of metrics
        """
        # Generate fingerprints once
        X_fp, valid_idx = generate_fingerprints(
            X_smiles,
            radius=self.fp_radius,
            n_bits=self.fp_bits
        )
        
        y_valid = y[valid_idx]
        
        # Cross-validation
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        
        scores = {
            'accuracy': [],
            'f1': [],
            'roc_auc': [],
        }
        
        for fold, (train_idx, val_idx) in enumerate(cv.split(X_fp, y_valid)):
            X_train, X_val = X_fp[train_idx], X_fp[val_idx]
            y_train, y_val = y_valid[train_idx], y_valid[val_idx]
            
            # Train
            self.model.fit(X_train, y_train)
            
            # Predict
            y_pred = self.model.predict(X_val)
            y_prob = self.model.predict_proba(X_val)[:, 1]
            
            # Metrics
            scores['accuracy'].append(accuracy_score(y_val, y_pred))
            scores['f1'].append(f1_score(y_val, y_pred, zero_division=0))
            
            if len(np.unique(y_val)) > 1:
                scores['roc_auc'].append(roc_auc_score(y_val, y_prob))
            
            logger.info(f"Fold {fold+1}: Acc={scores['accuracy'][-1]:.4f}, "
                       f"F1={scores['f1'][-1]:.4f}")
        
        # Aggregate
        results = {}
        for metric, values in scores.items():
            if values:
                results[f'{metric}_mean'] = np.mean(values)
                results[f'{metric}_std'] = np.std(values)
        
        return results
    
    def get_feature_importance(self, top_k: int = 20) -> List[Tuple[int, float]]:
        """Get top-k most important fingerprint bits."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted first")
        
        importances = self.model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_k]
        
        return [(int(idx), float(importances[idx])) for idx in indices]


# =============================================================================
# MAIN TRAINING FUNCTION
# =============================================================================

def train_baseline(
    train_path: str,
    val_path: str,
    test_path: str,
    output_dir: str = None,
) -> Dict[str, Dict[str, float]]:
    """
    Train and evaluate Random Forest baseline.
    
    Args:
        train_path: Path to training CSV
        val_path: Path to validation CSV
        test_path: Path to test CSV
        output_dir: Directory to save results
    
    Returns:
        Dictionary with train/val/test metrics
    """
    # Load data
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)
    
    print(f"\n📁 Data loaded:")
    print(f"   Train: {len(train_df)} drugs")
    print(f"   Val:   {len(val_df)} drugs")
    print(f"   Test:  {len(test_df)} drugs")
    
    # Prepare data
    X_train = train_df['smiles'].tolist()
    y_train = train_df['y_pediatric'].values.astype(int)
    
    X_val = val_df['smiles'].tolist()
    y_val = val_df['y_pediatric'].values.astype(int)
    
    X_test = test_df['smiles'].tolist()
    y_test = test_df['y_pediatric'].values.astype(int)
    
    # Initialize and train model
    model = RandomForestBaseline(
        n_estimators=500,
        class_weight='balanced',
        fp_radius=2,  # ECFP4
        fp_bits=2048,
    )
    
    print("\n🔧 Training Random Forest baseline...")
    model.fit(X_train, y_train)
    
    # Evaluate
    results = {}
    
    print("\n📊 Evaluating on training set...")
    results['train'] = model.evaluate(X_train, y_train)
    print_metrics(results['train'], "Training Metrics")
    
    print("\n📊 Evaluating on validation set...")
    results['val'] = model.evaluate(X_val, y_val)
    print_metrics(results['val'], "Validation Metrics")
    
    print("\n📊 Evaluating on test set...")
    results['test'] = model.evaluate(X_test, y_test)
    print_metrics(results['test'], "Test Metrics")
    
    # Feature importance
    print("\n🔍 Top 10 Most Important Fingerprint Bits:")
    importances = model.get_feature_importance(top_k=10)
    for bit_idx, importance in importances:
        print(f"   Bit {bit_idx:>4}: {importance:.4f}")
    
    # Save results
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save metrics
        results_df = pd.DataFrame({
            'metric': list(results['test'].keys()),
            'train': [results['train'].get(k, 0) for k in results['test'].keys()],
            'val': [results['val'].get(k, 0) for k in results['test'].keys()],
            'test': list(results['test'].values()),
        })
        results_df.to_csv(output_path / 'baseline_results.csv', index=False)
        print(f"\n✅ Results saved to {output_path / 'baseline_results.csv'}")
    
    return results


if __name__ == "__main__":
    # Run baseline training
    train_baseline(
        train_path="../../data/processed/train.csv",
        val_path="../../data/processed/val.csv",
        test_path="../../data/processed/test.csv",
        output_dir="../../results/baseline",
    )
