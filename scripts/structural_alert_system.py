#!/usr/bin/env python3
"""
PediaTox Structural Alert System
===================================
Combines GNN predictions with structural toxicophore alerts for a
transparent, interpretable risk scoring system.

Traffic-light system:
  GREEN  (Low Risk)   - GNN prob < 0.3 AND alert_count == 0
  YELLOW (Caution)    - Mixed signals or moderate scores
  RED    (High Risk)  - GNN prob > 0.7 AND alert_count >= 2

Uses literature-corroborated toxicophore patterns from the
interpretability analysis.

Usage:
    python scripts/structural_alert_system.py
"""

import sys
import os
import json
import argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.data import Batch
from torch_geometric.nn import GCNConv, global_mean_pool
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.metrics import (
    roc_auc_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score
)
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data.mol_featurizer import MoleculeFeaturizer

MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

# Literature-corroborated pediatric toxicophore SMARTS
# Only patterns with enrichment >= 1.2x from toxicophore_analysis.csv
PEDIATRIC_ALERTS = {
    # Tier 1: High enrichment (10x) - strong pediatric concern
    'epoxide': {
        'smarts': '[OX2r3]',
        'enrichment': 10.0,
        'tier': 1,
        'mechanism': 'Reactive metabolite; fetal epoxide hydrolase 25-50% of adult',
        'reference': 'Buehler 1990, NEJM',
    },
    'phosphate': {
        'smarts': 'P(=O)(O)(O)O',
        'enrichment': 10.0,
        'tier': 1,
        'mechanism': 'Nephrotoxic; immature renal function in children',
        'reference': 'Herlitz 2010, Kidney Int',
    },
    'furan_heterocyclic_O': {
        'smarts': '[oR]',
        'enrichment': 10.0,
        'tier': 1,
        'mechanism': 'Bioactivation to cis-enedial; CYP2E1 age-dependent',
        'reference': 'Peterson 2013, Chem Res Toxicol',
    },
    'nitroso': {
        'smarts': '[NX2]=[OX1]',
        'enrichment': 10.0,
        'tier': 1,
        'mechanism': 'Methemoglobinemia; neonatal reductase ~50% of adult',
        'reference': 'Naisbitt 2002, Mol Pharmacol',
    },
    'quinone': {
        'smarts': 'O=C1C=CC(=O)C=C1',
        'enrichment': 10.0,
        'tier': 1,
        'mechanism': 'Redox cycling; immature antioxidant defenses',
        'reference': 'Bolton 2018, Chem Res Toxicol',
    },
    'azide': {
        'smarts': 'N=[N+]=[N-]',
        'enrichment': 10.0,
        'tier': 1,
        'mechanism': 'Complex IV inhibition; developing brain high ATP demand',
        'reference': 'Tat 2021, Clin Toxicol',
    },
    'acyl_halide': {
        'smarts': '[CX3](=[OX1])[F,Cl,Br,I]',
        'enrichment': 10.0,
        'tier': 1,
        'mechanism': 'Highly reactive electrophile',
        'reference': 'General reactive metabolite literature',
    },
    # Tier 2: Moderate enrichment (1.2-2x) - moderate concern
    'nitro_aromatic': {
        'smarts': '[$(c-[N+](=O)[O-])]',
        'enrichment': 1.39,
        'tier': 2,
        'mechanism': 'Nitroreduction to reactive amines; immature gut microbiome',
        'reference': 'Hughes 2017, Chem Res Toxicol',
    },
    'sulfonamide': {
        'smarts': 'S(=O)(=O)N',
        'enrichment': 1.24,
        'tier': 2,
        'mechanism': 'Neonatal kernicterus via bilirubin displacement; UGT1A1 at 1% of adult',
        'reference': 'Hale 2013, Trop Med Int Health',
    },
}


class HybridGNNFP(nn.Module):
    """Hybrid GNN + Morgan Fingerprint model (identical to best model)."""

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


def screen_molecule(smiles):
    """Screen a molecule against all pediatric structural alerts."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {'alerts': [], 'total_alerts': 0, 'tier1_alerts': 0, 'tier2_alerts': 0}

    alerts = []
    for name, info in PEDIATRIC_ALERTS.items():
        pattern = Chem.MolFromSmarts(info['smarts'])
        if pattern is None:
            continue
        matches = mol.GetSubstructMatches(pattern)
        if matches:
            alerts.append({
                'name': name,
                'count': len(matches),
                'tier': info['tier'],
                'enrichment': info['enrichment'],
                'mechanism': info['mechanism'],
                'reference': info['reference'],
            })

    tier1 = sum(1 for a in alerts if a['tier'] == 1)
    tier2 = sum(1 for a in alerts if a['tier'] == 2)

    return {
        'alerts': alerts,
        'total_alerts': len(alerts),
        'tier1_alerts': tier1,
        'tier2_alerts': tier2,
    }


def compute_risk_score(gnn_prob, alert_info):
    """
    Compute combined risk score from GNN probability and structural alerts.

    Score = w1 * gnn_prob + w2 * alert_score
    where alert_score = (tier1_alerts * 3 + tier2_alerts * 1) / max_possible
    """
    # Alert score: tier 1 counts 3x, tier 2 counts 1x
    max_alert_score = len([a for a in PEDIATRIC_ALERTS.values() if a['tier'] == 1]) * 3 + \
                      len([a for a in PEDIATRIC_ALERTS.values() if a['tier'] == 2])
    alert_score = (alert_info['tier1_alerts'] * 3 + alert_info['tier2_alerts']) / max_alert_score

    # Weighted combination (GNN is primary, alerts supplement)
    w_gnn = 0.7
    w_alert = 0.3
    combined = w_gnn * gnn_prob + w_alert * alert_score

    return combined, alert_score


def assign_traffic_light(combined_score, gnn_prob, alert_info):
    """Assign traffic light risk level."""
    if gnn_prob < 0.3 and alert_info['tier1_alerts'] == 0:
        return 'GREEN'
    elif gnn_prob > 0.7 and alert_info['total_alerts'] >= 2:
        return 'RED'
    elif gnn_prob > 0.8 or alert_info['tier1_alerts'] >= 2:
        return 'RED'
    elif gnn_prob > 0.5 or alert_info['tier1_alerts'] >= 1:
        return 'YELLOW'
    elif alert_info['total_alerts'] >= 2:
        return 'YELLOW'
    else:
        return 'GREEN'


def main():
    parser = argparse.ArgumentParser(description='PediaTox Structural Alert System')
    parser.add_argument('--data_dir', type=str, default='data/processed')
    parser.add_argument('--model_path', type=str, default='results/gnn/hybrid/best_model.pt')
    parser.add_argument('--save_dir', type=str, default='results/structural_alerts')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else
                          'mps' if torch.backends.mps.is_available() else 'cpu')

    print("=" * 70)
    print("PediaTox Structural Alert System")
    print("=" * 70)

    # Load test data
    test_df = pd.read_csv(os.path.join(args.data_dir, 'test.csv'))
    print(f"\nTest set: {len(test_df)} drugs")

    # Load model if available
    model = None
    featurizer = MoleculeFeaturizer()
    if os.path.exists(args.model_path):
        model = HybridGNNFP().to(device)
        state = torch.load(args.model_path, map_location=device, weights_only=False)
        model.load_state_dict(state)
        model.eval()
        print(f"Model loaded from {args.model_path}")
    else:
        print(f"WARNING: Model not found at {args.model_path}, using alert-only scoring")

    # Screen all drugs
    results = []
    for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Screening"):
        smiles = row['smiles']
        drug_name = row['drug_name']
        true_label = int(row['y_pediatric'])

        # Structural alert screening
        alert_info = screen_molecule(smiles)

        # GNN prediction
        gnn_prob = 0.5  # default if no model
        if model is not None:
            graph = featurizer.smiles_to_graph(smiles)
            if graph is not None:
                mol = Chem.MolFromSmiles(smiles)
                fp = torch.tensor(MORGAN_GEN.GetFingerprintAsNumPy(mol), dtype=torch.float).unsqueeze(0).to(device)
                graph = graph.to(device)
                # Add batch attribute for single molecule
                graph.batch = torch.zeros(graph.x.shape[0], dtype=torch.long, device=device)
                with torch.no_grad():
                    logit = model(graph, fp).squeeze()
                    gnn_prob = torch.sigmoid(logit).item()

        # Combined scoring
        combined_score, alert_score = compute_risk_score(gnn_prob, alert_info)
        traffic_light = assign_traffic_light(combined_score, gnn_prob, alert_info)

        results.append({
            'drug_name': drug_name,
            'smiles': smiles,
            'true_label': true_label,
            'gnn_prob': gnn_prob,
            'alert_score': alert_score,
            'combined_score': combined_score,
            'traffic_light': traffic_light,
            'total_alerts': alert_info['total_alerts'],
            'tier1_alerts': alert_info['tier1_alerts'],
            'tier2_alerts': alert_info['tier2_alerts'],
            'alert_details': alert_info['alerts'],
        })

    results_df = pd.DataFrame(results)

    # Analysis
    print(f"\n{'=' * 70}")
    print("STRUCTURAL ALERT ANALYSIS")
    print(f"{'=' * 70}")

    # Alert distribution
    print(f"\nAlert Distribution:")
    print(f"  Drugs with 0 alerts: {(results_df['total_alerts'] == 0).sum()}")
    print(f"  Drugs with 1 alert:  {(results_df['total_alerts'] == 1).sum()}")
    print(f"  Drugs with 2+ alerts: {(results_df['total_alerts'] >= 2).sum()}")
    print(f"  Drugs with Tier 1:    {(results_df['tier1_alerts'] > 0).sum()}")

    # Alert-toxicity correlation
    print(f"\nToxicity rate by alert count:")
    for n_alerts in range(4):
        mask = results_df['total_alerts'] == n_alerts if n_alerts < 3 else results_df['total_alerts'] >= 3
        label = f"{n_alerts}" if n_alerts < 3 else "3+"
        if mask.sum() > 0:
            toxic_rate = results_df.loc[mask, 'true_label'].mean()
            print(f"  {label} alerts: {mask.sum()} drugs, {toxic_rate*100:.1f}% toxic")

    # Traffic light distribution
    print(f"\nTraffic Light Distribution:")
    for color in ['GREEN', 'YELLOW', 'RED']:
        mask = results_df['traffic_light'] == color
        n = mask.sum()
        if n > 0:
            toxic_rate = results_df.loc[mask, 'true_label'].mean()
            print(f"  {color:6s}: {n:3d} drugs ({toxic_rate*100:.1f}% actually toxic)")

    # Combined scoring performance
    print(f"\n{'=' * 70}")
    print("SCORING PERFORMANCE COMPARISON")
    print(f"{'=' * 70}")

    # GNN-only AUC
    try:
        gnn_auc = roc_auc_score(results_df['true_label'], results_df['gnn_prob'])
    except ValueError:
        gnn_auc = 0.5

    # Alert-only AUC
    try:
        alert_auc = roc_auc_score(results_df['true_label'], results_df['alert_score'])
    except ValueError:
        alert_auc = 0.5

    # Combined AUC
    try:
        combined_auc = roc_auc_score(results_df['true_label'], results_df['combined_score'])
    except ValueError:
        combined_auc = 0.5

    print(f"\n  GNN-only ROC-AUC:      {gnn_auc:.4f}")
    print(f"  Alert-only ROC-AUC:    {alert_auc:.4f}")
    print(f"  Combined ROC-AUC:      {combined_auc:.4f}")

    # Traffic light as classifier
    tl_preds = (results_df['traffic_light'] != 'GREEN').astype(int)
    tl_ba = balanced_accuracy_score(results_df['true_label'], tl_preds)
    tl_f1 = f1_score(results_df['true_label'], tl_preds)
    tl_prec = precision_score(results_df['true_label'], tl_preds, zero_division=0)
    tl_rec = recall_score(results_df['true_label'], tl_preds, zero_division=0)

    print(f"\n  Traffic Light Classifier (RED/YELLOW vs GREEN):")
    print(f"    Balanced Accuracy: {tl_ba:.4f}")
    print(f"    F1 Score:          {tl_f1:.4f}")
    print(f"    Precision:         {tl_prec:.4f}")
    print(f"    Recall:            {tl_rec:.4f}")

    # Most alerted patterns
    print(f"\n{'=' * 70}")
    print("MOST TRIGGERED ALERTS")
    print(f"{'=' * 70}")

    alert_counts = defaultdict(int)
    alert_in_toxic = defaultdict(int)
    for r in results:
        for a in r['alert_details']:
            alert_counts[a['name']] += 1
            if r['true_label'] == 1:
                alert_in_toxic[a['name']] += 1

    print(f"\n{'Pattern':<25} {'Total':>6} {'Toxic':>6} {'PPV':>8}")
    print("-" * 50)
    for name, count in sorted(alert_counts.items(), key=lambda x: -x[1]):
        toxic = alert_in_toxic.get(name, 0)
        ppv = toxic / count if count > 0 else 0
        print(f"  {name:<23} {count:>6} {toxic:>6} {ppv:>8.1%}")

    # Case studies: Interesting examples
    print(f"\n{'=' * 70}")
    print("CASE STUDIES")
    print(f"{'=' * 70}")

    # True positives caught by alerts
    tp_alerts = results_df[(results_df['true_label'] == 1) & (results_df['tier1_alerts'] > 0)]
    if len(tp_alerts) > 0:
        print(f"\nTrue Toxic with Tier-1 Alerts ({len(tp_alerts)}):")
        for _, row in tp_alerts.head(5).iterrows():
            alerts_str = ', '.join([a['name'] for a in row['alert_details'] if a['tier'] == 1])
            print(f"  {row['drug_name']:<30} GNN={row['gnn_prob']:.3f} | {alerts_str}")

    # False positives: GNN says toxic but no alerts
    fp_no_alerts = results_df[(results_df['true_label'] == 0) & (results_df['gnn_prob'] > 0.5) &
                              (results_df['total_alerts'] == 0)]
    if len(fp_no_alerts) > 0:
        print(f"\nFalse Positives without alerts ({len(fp_no_alerts)}):")
        for _, row in fp_no_alerts.head(5).iterrows():
            print(f"  {row['drug_name']:<30} GNN={row['gnn_prob']:.3f} | No alerts -> Possible FP correction")

    # Save results
    os.makedirs(args.save_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Save full results
    save_results = []
    for r in results:
        save_r = {k: v for k, v in r.items() if k != 'alert_details'}
        save_r['alerts'] = [a['name'] for a in r['alert_details']]
        save_results.append(save_r)

    results_path = os.path.join(args.save_dir, f'alert_screening_{timestamp}.json')
    with open(results_path, 'w') as f:
        json.dump({
            'experiment': 'structural_alert_system',
            'n_drugs': len(results),
            'performance': {
                'gnn_only_auc': gnn_auc,
                'alert_only_auc': alert_auc,
                'combined_auc': combined_auc,
                'traffic_light_balanced_accuracy': tl_ba,
                'traffic_light_f1': tl_f1,
            },
            'alert_counts': dict(alert_counts),
            'pediatric_alerts': {k: {kk: vv for kk, vv in v.items() if kk != 'smarts'}
                                 for k, v in PEDIATRIC_ALERTS.items()},
            'results': save_results,
            'timestamp': timestamp,
        }, f, indent=2, default=str)

    # Save CSV for easy viewing
    csv_path = os.path.join(args.save_dir, f'risk_scores_{timestamp}.csv')
    save_df = results_df[['drug_name', 'smiles', 'true_label', 'gnn_prob',
                          'alert_score', 'combined_score', 'traffic_light',
                          'total_alerts', 'tier1_alerts', 'tier2_alerts']].copy()
    save_df.to_csv(csv_path, index=False)

    print(f"\nResults saved to {results_path}")
    print(f"CSV saved to {csv_path}")


if __name__ == '__main__':
    main()
