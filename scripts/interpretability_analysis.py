#!/usr/bin/env python3
"""
PediaTox Interpretability Analysis
===================================
Comprehensive model interpretability for the hybrid GNN+Fingerprint model.

Features:
1. SHAP analysis for fingerprint feature importance
2. Atom-level attribution using gradient-based methods
3. Substructure/toxicophore analysis
4. Case study visualizations

"""

import sys
import os
import json
import argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.data import Batch
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from tqdm import tqdm

# RDKit imports
from rdkit import Chem
from rdkit.Chem import AllChem, Draw, rdFingerprintGenerator
from rdkit.Chem import Descriptors
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit import DataStructs

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data.mol_featurizer import MoleculeFeaturizer

# Create Morgan fingerprint generator
MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


# ==============================================================================
# Model Definition (same as training)
# ==============================================================================

class HybridGNNFP(nn.Module):
    """Hybrid model combining GNN and Morgan Fingerprints."""
    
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
    
    def get_embeddings(self, data, fp):
        """Get intermediate embeddings for analysis."""
        x = self.node_encoder(data.x)
        
        for conv, norm in zip(self.convs, self.norms):
            x_new = conv(x, data.edge_index)
            x_new = norm(x_new)
            x_new = torch.relu(x_new)
            x = x_new + x
        
        graph_emb = self.pool(x, data.batch)
        fp_emb = self.fp_encoder(fp)
        
        return graph_emb, fp_emb, x  # Return node embeddings too


# ==============================================================================
# 1. SHAP Analysis for Fingerprint Features
# ==============================================================================

def compute_fingerprint_importance(model, dataset, device, num_samples=100):
    """
    Compute fingerprint bit importance using gradient-based attribution.
    
    This is more efficient than SHAP for high-dimensional fingerprints.
    """
    print("\n" + "="*60)
    print("FINGERPRINT FEATURE IMPORTANCE ANALYSIS")
    print("="*60)
    
    model.eval()
    
    # Collect gradients for all fingerprint bits
    fp_gradients = []
    fp_values = []
    predictions = []
    labels = []
    
    # Sample subset for efficiency
    indices = np.random.choice(len(dataset), min(num_samples, len(dataset)), replace=False)
    
    for idx in tqdm(indices, desc="Computing gradients"):
        graph, fp, label = dataset[idx]
        graph = Batch.from_data_list([graph]).to(device)
        fp_tensor = torch.tensor(fp, dtype=torch.float32).unsqueeze(0).to(device)
        fp_tensor.requires_grad_(True)
        
        # Forward pass
        logits = model(graph, fp_tensor)
        prob = torch.sigmoid(logits)
        
        # Backward pass - gradient w.r.t. fingerprint
        model.zero_grad()
        prob.backward()
        
        # Collect results
        fp_gradients.append(fp_tensor.grad.cpu().numpy().squeeze())
        fp_values.append(fp)
        predictions.append(prob.item())
        labels.append(label)
    
    fp_gradients = np.array(fp_gradients)
    fp_values = np.array(fp_values)
    
    # Compute importance as mean absolute gradient * feature value
    importance = np.abs(fp_gradients) * fp_values
    mean_importance = importance.mean(axis=0)
    
    # Find top important bits
    top_k = 50
    top_indices = np.argsort(mean_importance)[::-1][:top_k]
    
    print(f"\nTop {top_k} most important fingerprint bits:")
    print("-" * 40)
    
    importance_data = []
    for i, idx in enumerate(top_indices[:20]):
        print(f"  Bit {idx}: importance = {mean_importance[idx]:.6f}")
        importance_data.append({
            'bit_index': int(idx),
            'importance': float(mean_importance[idx]),
            'rank': i + 1
        })
    
    return {
        'mean_importance': mean_importance,
        'top_bits': top_indices.tolist(),
        'importance_data': importance_data
    }


def map_fingerprint_bits_to_substructures(smiles_list, top_bits, radius=2):
    """
    Map fingerprint bits back to their corresponding molecular substructures.
    """
    print("\n" + "="*60)
    print("MAPPING FINGERPRINT BITS TO SUBSTRUCTURES")
    print("="*60)
    
    bit_to_smarts = defaultdict(list)
    
    for smiles in tqdm(smiles_list[:200], desc="Analyzing substructures"):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        
        # Get bit info - which atoms contribute to each bit
        bi = {}
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=2048, bitInfo=bi)
        
        for bit_idx in top_bits[:30]:
            if bit_idx in bi:
                for atom_idx, r in bi[bit_idx]:
                    # Get the environment around this atom
                    env = Chem.FindAtomEnvironmentOfRadiusN(mol, r, atom_idx)
                    if env:
                        amap = {}
                        submol = Chem.PathToSubmol(mol, env, atomMap=amap)
                        if submol:
                            try:
                                smarts = Chem.MolToSmarts(submol)
                                if smarts and len(smarts) < 100:
                                    bit_to_smarts[bit_idx].append(smarts)
                            except:
                                pass
    
    # Find most common substructure for each bit
    bit_substructures = {}
    for bit_idx in top_bits[:30]:
        if bit_idx in bit_to_smarts:
            smarts_list = bit_to_smarts[bit_idx]
            if smarts_list:
                # Get most common
                from collections import Counter
                counter = Counter(smarts_list)
                most_common = counter.most_common(3)
                bit_substructures[bit_idx] = most_common
                print(f"  Bit {bit_idx}: {most_common[0][0]} (count: {most_common[0][1]})")
    
    return bit_substructures


# ==============================================================================
# 2. Atom-Level Attribution (GNN Interpretation)
# ==============================================================================

def compute_atom_importance(model, graph, fp, device):
    """
    Compute atom-level importance using integrated gradients.
    """
    model.eval()
    
    graph = Batch.from_data_list([graph]).to(device)
    fp_tensor = torch.tensor(fp, dtype=torch.float32).unsqueeze(0).to(device)
    
    # Get node features
    x = graph.x.clone().requires_grad_(True)
    
    # Forward pass with gradient tracking
    node_emb = model.node_encoder(x)
    
    for conv, norm in zip(model.convs, model.norms):
        node_emb_new = conv(node_emb, graph.edge_index)
        node_emb_new = norm(node_emb_new)
        node_emb_new = torch.relu(node_emb_new)
        node_emb = node_emb_new + node_emb
    
    graph_emb = model.pool(node_emb, graph.batch)
    fp_emb = model.fp_encoder(fp_tensor)
    combined = torch.cat([graph_emb, fp_emb], dim=1)
    logits = model.classifier(combined)
    prob = torch.sigmoid(logits)
    
    # Backward
    model.zero_grad()
    prob.backward()
    
    # Atom importance = sum of absolute gradients over features
    atom_importance = torch.abs(x.grad).sum(dim=1).cpu().numpy()
    
    # Normalize to [0, 1]
    if atom_importance.max() > 0:
        atom_importance = atom_importance / atom_importance.max()
    
    return atom_importance


def visualize_atom_importance(smiles, atom_importance, output_path, title="Atom Importance"):
    """
    Create a molecule visualization with atoms colored by importance.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return
    
    # Create color map (blue = low, red = high importance)
    atom_colors = {}
    for i, imp in enumerate(atom_importance):
        # Map importance to RGB (blue to red) - convert to Python float for RDKit C++ compatibility
        r = float(imp)
        b = float(1 - imp)
        g = 0.0
        atom_colors[i] = (r, g, b)
    
    # Draw molecule
    drawer = rdMolDraw2D.MolDraw2DCairo(400, 400)
    drawer.drawOptions().addAtomIndices = False
    
    # Highlight all atoms with their colors
    highlight_atoms = list(range(mol.GetNumAtoms()))
    highlight_colors = atom_colors
    
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer, mol,
        highlightAtoms=highlight_atoms,
        highlightAtomColors=highlight_colors
    )
    drawer.FinishDrawing()
    
    # Save
    with open(output_path, 'wb') as f:
        f.write(drawer.GetDrawingText())
    
    print(f"Saved atom importance visualization to {output_path}")


# ==============================================================================
# 3. Substructure/Toxicophore Analysis
# ==============================================================================

# Known toxicophore SMARTS patterns
TOXICOPHORE_PATTERNS = {
    'nitro_aromatic': '[$(c-[N+](=O)[O-])]',
    'epoxide': '[OX2r3]',
    'aldehyde': '[CH]=O',
    'michael_acceptor': '[#6]=[#6]-[#6]=O',
    'acyl_halide': '[CX3](=[OX1])[F,Cl,Br,I]',
    'azide': 'N=[N+]=[N-]',
    'nitroso': '[NX2]=[OX1]',
    'hydrazine': '[NX3][NX3]',
    'primary_aromatic_amine': '[cX3]([#1])[NX3H2]',
    'halogenated_aromatic': 'c[F,Cl,Br,I]',
    'quinone': 'O=C1C=CC(=O)C=C1',
    'phenol': 'c1ccccc1O',
    'sulfonamide': 'S(=O)(=O)N',
    'carboxylic_acid': 'C(=O)O',
    'ester': 'C(=O)O[#6]',
    'amide': 'C(=O)N',
    'ether': '[OD2]([#6])[#6]',
    'thiol': '[#16X2H]',
    'phosphate': 'P(=O)(O)(O)O',
    'aromatic_ring': 'c1ccccc1',
    'heterocyclic_N': '[nR]',
    'heterocyclic_O': '[oR]',
    'heterocyclic_S': '[sR]',
}


def analyze_toxicophores(df, output_dir):
    """
    Analyze which toxicophore patterns are enriched in toxic vs non-toxic drugs.
    """
    print("\n" + "="*60)
    print("TOXICOPHORE ANALYSIS")
    print("="*60)
    
    results = []
    
    for name, smarts in tqdm(TOXICOPHORE_PATTERNS.items(), desc="Analyzing patterns"):
        try:
            pattern = Chem.MolFromSmarts(smarts)
            if pattern is None:
                continue
            
            toxic_count = 0
            toxic_total = 0
            nontoxic_count = 0
            nontoxic_total = 0
            
            for _, row in df.iterrows():
                mol = Chem.MolFromSmiles(row['smiles'])
                if mol is None:
                    continue
                
                has_pattern = mol.HasSubstructMatch(pattern)
                
                if row['y_pediatric'] == 1:
                    toxic_total += 1
                    if has_pattern:
                        toxic_count += 1
                else:
                    nontoxic_total += 1
                    if has_pattern:
                        nontoxic_count += 1
            
            toxic_rate = toxic_count / toxic_total if toxic_total > 0 else 0
            nontoxic_rate = nontoxic_count / nontoxic_total if nontoxic_total > 0 else 0
            enrichment = toxic_rate / nontoxic_rate if nontoxic_rate > 0 else float('inf')
            
            results.append({
                'pattern': name,
                'smarts': smarts,
                'toxic_count': toxic_count,
                'toxic_rate': toxic_rate,
                'nontoxic_count': nontoxic_count,
                'nontoxic_rate': nontoxic_rate,
                'enrichment_ratio': enrichment if enrichment != float('inf') else 10.0
            })
            
        except Exception as e:
            print(f"Error with pattern {name}: {e}")
    
    # Sort by enrichment
    results = sorted(results, key=lambda x: x['enrichment_ratio'], reverse=True)
    
    print("\nToxicophore Enrichment Analysis:")
    print("-" * 60)
    print(f"{'Pattern':<25} {'Toxic%':>8} {'NonTox%':>8} {'Enrich':>8}")
    print("-" * 60)
    
    for r in results[:15]:
        print(f"{r['pattern']:<25} {r['toxic_rate']*100:>7.1f}% {r['nontoxic_rate']*100:>7.1f}% {r['enrichment_ratio']:>7.2f}x")
    
    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_dir / 'toxicophore_analysis.csv', index=False)
    
    # Create visualization
    plt.figure(figsize=(12, 8))
    patterns = [r['pattern'] for r in results[:15]]
    toxic_rates = [r['toxic_rate'] * 100 for r in results[:15]]
    nontoxic_rates = [r['nontoxic_rate'] * 100 for r in results[:15]]
    
    x = np.arange(len(patterns))
    width = 0.35
    
    plt.barh(x - width/2, toxic_rates, width, label='Toxic Drugs', color='#e74c3c', alpha=0.8)
    plt.barh(x + width/2, nontoxic_rates, width, label='Non-Toxic Drugs', color='#27ae60', alpha=0.8)
    
    plt.yticks(x, patterns)
    plt.xlabel('Percentage of Drugs with Pattern (%)')
    plt.title('Toxicophore Enrichment in Pediatric Toxicity')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / 'toxicophore_enrichment.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    return results


# ==============================================================================
# 4. Case Study Visualizations
# ==============================================================================

def create_case_studies(model, dataset, smiles_list, names_list, device, output_dir):
    """
    Create detailed case studies for interesting predictions.
    """
    print("\n" + "="*60)
    print("CASE STUDY ANALYSIS")
    print("="*60)
    
    model.eval()
    case_studies = []
    
    # Get predictions for all drugs
    predictions = []
    for i in range(len(dataset)):
        graph, fp, label = dataset[i]
        graph_batch = Batch.from_data_list([graph]).to(device)
        fp_tensor = torch.tensor(fp, dtype=torch.float32).unsqueeze(0).to(device)
        
        with torch.no_grad():
            logits = model(graph_batch, fp_tensor)
            prob = torch.sigmoid(logits).item()
        
        predictions.append({
            'index': i,
            'smiles': smiles_list[i] if i < len(smiles_list) else 'N/A',
            'name': names_list[i] if i < len(names_list) else 'Drug_' + str(i),
            'true_label': label,
            'pred_prob': prob,
            'pred_label': 1 if prob > 0.5 else 0,
            'correct': (prob > 0.5) == (label == 1)
        })
    
    predictions_df = pd.DataFrame(predictions)
    
    # Select interesting cases
    # 1. High confidence correct toxic predictions
    high_conf_toxic = predictions_df[(predictions_df['true_label'] == 1) & 
                                      (predictions_df['pred_prob'] > 0.9)].head(3)
    
    # 2. High confidence correct non-toxic predictions  
    high_conf_safe = predictions_df[(predictions_df['true_label'] == 0) & 
                                     (predictions_df['pred_prob'] < 0.3)].head(3)
    
    # 3. Interesting misclassifications
    false_negatives = predictions_df[(predictions_df['true_label'] == 1) & 
                                      (predictions_df['pred_prob'] < 0.3)].head(2)
    false_positives = predictions_df[(predictions_df['true_label'] == 0) & 
                                      (predictions_df['pred_prob'] > 0.7)].head(2)
    
    case_study_dir = output_dir / 'case_studies'
    case_study_dir.mkdir(exist_ok=True)
    
    for category, cases, color in [
        ('High Confidence Toxic', high_conf_toxic, 'red'),
        ('High Confidence Safe', high_conf_safe, 'green'),
        ('False Negatives', false_negatives, 'orange'),
        ('False Positives', false_positives, 'purple')
    ]:
        print(f"\n{category}:")
        for _, case in cases.iterrows():
            print(f"  {case['name']}: pred={case['pred_prob']:.3f}, true={case['true_label']}")
            
            # Get atom importance
            idx = case['index']
            graph, fp, _ = dataset[idx]
            atom_importance = compute_atom_importance(model, graph, fp, device)
            
            # Visualize
            safe_name = case['name'].replace('/', '_').replace(' ', '_')[:30]
            output_path = case_study_dir / f"{category.replace(' ', '_')}_{safe_name}.png"
            visualize_atom_importance(case['smiles'], atom_importance, str(output_path), 
                                     title=f"{case['name']} (pred={case['pred_prob']:.2f})")
            
            case_studies.append({
                'category': category,
                'name': case['name'],
                'smiles': case['smiles'],
                'true_label': int(case['true_label']),
                'pred_prob': float(case['pred_prob']),
                'visualization': str(output_path)
            })
    
    return case_studies


# ==============================================================================
# 5. Summary Figures
# ==============================================================================

def create_summary_figures(fp_importance, toxicophore_results, output_dir):
    """Create publication-quality summary figures."""
    
    # Figure 1: Fingerprint bit importance distribution
    plt.figure(figsize=(10, 6))
    importance = fp_importance['mean_importance']
    
    # Sort and plot top bits
    sorted_importance = np.sort(importance)[::-1]
    plt.plot(sorted_importance[:200], 'b-', linewidth=2)
    plt.xlabel('Fingerprint Bit Rank', fontsize=12)
    plt.ylabel('Mean Importance', fontsize=12)
    plt.title('Morgan Fingerprint Bit Importance Distribution', fontsize=14)
    plt.axhline(y=sorted_importance[50], color='r', linestyle='--', label=f'Top 50 threshold')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / 'fingerprint_importance_distribution.png', dpi=300)
    plt.close()
    
    # Figure 2: Feature contribution pie chart
    plt.figure(figsize=(8, 8))
    
    # Estimate GNN vs FP contribution (based on gradient magnitudes)
    top_50_importance = np.sum(sorted_importance[:50])
    rest_importance = np.sum(sorted_importance[50:])
    
    sizes = [top_50_importance, rest_importance]
    labels = ['Top 50 FP Bits\n(Key Features)', 'Other 1998 Bits\n(Minor Features)']
    colors = ['#e74c3c', '#3498db']
    
    plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    plt.title('Fingerprint Feature Contribution', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_dir / 'feature_contribution_pie.png', dpi=300)
    plt.close()
    
    print(f"\nSummary figures saved to {output_dir}")


# ==============================================================================
# Dataset Class
# ==============================================================================

class InterpretabilityDataset:
    """Dataset for interpretability analysis."""
    
    def __init__(self, csv_path: str, featurizer: MoleculeFeaturizer):
        self.data = []
        self.fingerprints = []
        self.labels = []
        self.smiles = []
        self.names = []
        
        df = pd.read_csv(csv_path)
        
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Loading data"):
            smiles = row['smiles']
            label = row['y_pediatric']
            
            graph = featurizer.smiles_to_graph(smiles)
            if graph is None:
                continue
            
            mol = Chem.MolFromSmiles(smiles)
            fp = np.array(MORGAN_GEN.GetFingerprintAsNumPy(mol))
            
            self.data.append(graph)
            self.fingerprints.append(fp)
            self.labels.append(label)
            self.smiles.append(smiles)
            self.names.append(row.get('name', row.get('Drug_Name', f'Drug_{len(self.data)}')))
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx], self.fingerprints[idx], self.labels[idx]


# ==============================================================================
# Main Execution
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description='PediaTox Interpretability Analysis')
    parser.add_argument('--model_path', type=str, 
                        default='results/gnn/hybrid/best_model.pt',
                        help='Path to trained model')
    parser.add_argument('--data_dir', type=str, 
                        default='data/processed',
                        help='Path to processed data directory')
    parser.add_argument('--output_dir', type=str, 
                        default='results/interpretability',
                        help='Output directory for results')
    args = parser.parse_args()
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 
                          'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    print("\nLoading model...")
    model = HybridGNNFP(node_dim=170, hidden_dim=128, fp_dim=2048, num_layers=3, dropout=0.3)
    
    checkpoint = torch.load(args.model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    print("Model loaded successfully!")
    
    # Load data
    print("\nLoading data...")
    featurizer = MoleculeFeaturizer()
    
    # Load all splits for comprehensive analysis
    train_df = pd.read_csv(Path(args.data_dir) / 'train.csv')
    val_df = pd.read_csv(Path(args.data_dir) / 'val.csv')
    test_df = pd.read_csv(Path(args.data_dir) / 'test.csv')
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    
    print(f"Total drugs: {len(all_df)}")
    print(f"  Toxic: {all_df['y_pediatric'].sum()}")
    print(f"  Non-toxic: {len(all_df) - all_df['y_pediatric'].sum()}")
    
    # Create dataset for test set (for predictions)
    test_dataset = InterpretabilityDataset(Path(args.data_dir) / 'test.csv', featurizer)
    
    # ===========================================================================
    # Run all analyses
    # ===========================================================================
    
    # 1. Fingerprint importance
    print("\n" + "="*70)
    print("PHASE 1: FINGERPRINT IMPORTANCE ANALYSIS")
    print("="*70)
    fp_importance = compute_fingerprint_importance(model, test_dataset, device, num_samples=100)
    
    # Map bits to substructures
    bit_substructures = map_fingerprint_bits_to_substructures(
        test_dataset.smiles, 
        fp_importance['top_bits']
    )
    
    # Save fingerprint results
    with open(output_dir / 'fingerprint_importance.json', 'w') as f:
        json.dump({
            'top_bits': fp_importance['top_bits'][:100],
            'importance_data': fp_importance['importance_data']
        }, f, indent=2)
    
    # 2. Toxicophore analysis
    print("\n" + "="*70)
    print("PHASE 2: TOXICOPHORE ENRICHMENT ANALYSIS")
    print("="*70)
    toxicophore_results = analyze_toxicophores(all_df, output_dir)
    
    # 3. Case studies
    print("\n" + "="*70)
    print("PHASE 3: CASE STUDY VISUALIZATIONS")
    print("="*70)
    case_studies = create_case_studies(
        model, test_dataset, 
        test_dataset.smiles, test_dataset.names,
        device, output_dir
    )
    
    # Save case studies
    with open(output_dir / 'case_studies.json', 'w') as f:
        json.dump(case_studies, f, indent=2)
    
    # 4. Summary figures
    print("\n" + "="*70)
    print("PHASE 4: CREATING SUMMARY FIGURES")
    print("="*70)
    create_summary_figures(fp_importance, toxicophore_results, output_dir)
    
    # ===========================================================================
    # Final Summary
    # ===========================================================================
    print("\n" + "="*70)
    print("INTERPRETABILITY ANALYSIS COMPLETE")
    print("="*70)
    print(f"\nOutputs saved to: {output_dir}")
    print("\nGenerated files:")
    for f in sorted(output_dir.glob('*')):
        print(f"  - {f.name}")
    
    # Print key findings
    print("\n" + "="*70)
    print("KEY FINDINGS")
    print("="*70)
    
    print(f"\n1. Top 5 Most Important Fingerprint Bits:")
    for item in fp_importance['importance_data'][:5]:
        print(f"   Bit {item['bit_index']}: importance = {item['importance']:.6f}")
    
    print(f"\n2. Top 5 Toxicophores (Enriched in Toxic Drugs):")
    for r in toxicophore_results[:5]:
        print(f"   {r['pattern']}: {r['enrichment_ratio']:.2f}x enrichment")
    
    print(f"\n3. Case Studies Generated: {len(case_studies)}")
    
    return {
        'fingerprint_importance': fp_importance,
        'toxicophore_results': toxicophore_results,
        'case_studies': case_studies
    }


if __name__ == '__main__':
    results = main()
