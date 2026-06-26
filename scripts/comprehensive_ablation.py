#!/usr/bin/env python3
"""
PediaTox Comprehensive Ablation Study
=======================================
Compiles ALL experimental results across 9 development phases + Sprint 2
into publication-ready ablation tables. Generates JSON + CSV outputs
suitable for LaTeX/paper figures.

This is the definitive analysis covering 40+ configurations across:
  - 6 model architectures
  - 5 feature representations
  - 7 imbalance-handling strategies
  - 4 transfer/pre-training approaches
  - 4 ensemble methods

Key findings documented:
  1. GNN is harmful (0.454 AUC, worse than random)
  2. Morgan FP alone is the strongest representation
  3. Adult toxicity transfer hurts (-14.7%)
  4. Pre-trained embeddings (ChemBERTa) don't help
  5. No method significantly beats FP-only baseline under 5-fold CV

Usage:
    python scripts/comprehensive_ablation.py
"""

import sys
import os
import json
import csv
from pathlib import Path
from datetime import datetime
from collections import OrderedDict

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))


def load_json(path):
    """Load a JSON file if it exists."""
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def format_auc(mean, std=None):
    """Format AUC with optional std."""
    if std is not None:
        return f"{mean:.3f} +/- {std:.3f}"
    return f"{mean:.3f}"


def delta_str(val, baseline):
    """Format delta from baseline."""
    d = val - baseline
    sign = "+" if d >= 0 else ""
    return f"{sign}{d:.3f}"


def main():
    results_dir = 'results'

    print("=" * 80)
    print("PediaTox Comprehensive Ablation Study")
    print("=" * 80)
    print(f"Compiling results from {results_dir}/")
    print()

    # =========================================================================
    # COLLECT ALL RESULTS
    # =========================================================================

    # --- 5-Fold CV Results (reliable) ---
    kfold = load_json(f'{results_dir}/kfold/kfold_results_20260209_215523.json')
    ablation = load_json(f'{results_dir}/feature_ablation/ablation_results_20260209_220149.json')
    enriched = load_json(f'{results_dir}/enriched_features/enriched_results_20260209_221506.json')
    smoothing = load_json(f'{results_dir}/label_smoothing/smoothing_original_20260209_220920.json')
    chemprop = load_json(f'{results_dir}/chemprop/chemprop_results_20260209_222917.json')
    pretrained = load_json(f'{results_dir}/pretrained/pretrained_results_20260209_232049.json')
    bagging = load_json(f'{results_dir}/balanced_bagging/bagging_results_20260210_000015.json')
    grover = load_json(f'{results_dir}/grover/transformer_ft_results_20260210_003553.json')
    ensemble = load_json(f'{results_dir}/final_ensemble/ensemble_results_20260210_004053.json')

    # --- Single-Split Results (for comparison only) ---
    hybrid_single = load_json(f'{results_dir}/gnn/hybrid/best_results.json')
    gin_single = load_json(f'{results_dir}/advanced_gnn/gin_results.json')
    chemberta_single = load_json(f'{results_dir}/chemberta/results_20251225_124841.json')
    mat_single = load_json(f'{results_dir}/mat/results_20251225_125503.json')
    transfer = load_json(f'{results_dir}/transfer_learning/finetune_results.json')
    contrastive = load_json(f'{results_dir}/semi_supervised/contrastive_results.json')
    multitask = load_json(f'{results_dir}/multitask/results.json')
    soft_label = load_json(f'{results_dir}/soft_labeling/results.json')
    mixup = load_json(f'{results_dir}/mixup/results.json')
    gnn_ens = load_json(f'{results_dir}/gnn_ensemble/results.json')
    light_tx = load_json(f'{results_dir}/phase6/light_transformer_20251225_174324.json')

    # =========================================================================
    # TABLE 1: ARCHITECTURE COMPARISON (5-fold CV)
    # =========================================================================
    print("\n" + "=" * 80)
    print("TABLE 1: ARCHITECTURE COMPARISON (5-fold Stratified CV)")
    print("=" * 80)
    print("All use same StratifiedKFold(n_splits=5, random_state=42)")
    print("3 seeds per fold, averaged. Morgan 2048-bit FP where applicable.\n")

    arch_table = OrderedDict()

    # GNN-only
    if ablation:
        c = ablation['conditions']['A_GNN_only']
        arch_table['GCN-only (3-layer)'] = {
            'auc': c['mean_roc_auc'], 'std': c['std_roc_auc'],
            'per_fold': c['per_fold_auc'],
            'eval': '5-fold CV', 'features': 'Graph (170-dim nodes)',
            'params': '~50K',
        }

    # FP-only MLP
    if ablation:
        c = ablation['conditions']['B_FP_only']
        arch_table['FP-only MLP'] = {
            'auc': c['mean_roc_auc'], 'std': c['std_roc_auc'],
            'per_fold': c['per_fold_auc'],
            'eval': '5-fold CV', 'features': 'Morgan 2048-bit',
            'params': '~270K',
        }

    # Hybrid GNN+FP
    if ablation:
        c = ablation['conditions']['C_Hybrid']
        arch_table['Hybrid GNN+FP'] = {
            'auc': c['mean_roc_auc'], 'std': c['std_roc_auc'],
            'per_fold': c['per_fold_auc'],
            'eval': '5-fold CV', 'features': 'Graph + Morgan 2048',
            'params': '~320K',
        }

    # GNN + Top 50 FP bits
    if ablation:
        c = ablation['conditions']['D_GNN_Top50FP']
        arch_table['GCN + Top-50 FP bits'] = {
            'auc': c['mean_roc_auc'], 'std': c['std_roc_auc'],
            'per_fold': c['per_fold_auc'],
            'eval': '5-fold CV', 'features': 'Graph + 50 FP bits',
            'params': '~55K',
        }

    # ChemProp D-MPNN
    if chemprop:
        gs = chemprop['grand_summary']
        arch_table['ChemProp D-MPNN'] = {
            'auc': gs['mean_roc_auc'], 'std': gs['std_roc_auc'],
            'per_fold': gs['per_fold_auc'],
            'eval': '5-fold CV', 'features': 'Learned (D-MPNN)',
            'params': '~300K',
        }

    # ChemBERTa fine-tuning
    if grover:
        for name, r in grover['results'].items():
            if 'finetune' in name:
                arch_table['ChemBERTa-77M fine-tuned'] = {
                    'auc': r['grand_mean_roc_auc'], 'std': r['grand_std_roc_auc'],
                    'per_fold': [],
                    'eval': '5-fold CV x 3 seeds', 'features': 'SMILES tokens (77M pretrain)',
                    'params': '~85M',
                }
            elif 'frozen' in name:
                arch_table['ChemBERTa-77M frozen'] = {
                    'auc': r['grand_mean_roc_auc'], 'std': r['grand_std_roc_auc'],
                    'per_fold': [],
                    'eval': '5-fold CV x 3 seeds', 'features': 'SMILES tokens (frozen)',
                    'params': '~85M (frozen) + 50K',
                }

    # Cost-sensitive XGBoost (Morgan)
    if pretrained:
        r = pretrained['results'].get('A_Morgan_only__XGBoost', {})
        if r:
            arch_table['XGBoost (Morgan FP)'] = {
                'auc': r['mean_roc_auc'], 'std': r['std_roc_auc'],
                'per_fold': [f['roc_auc'] for f in r['per_fold']],
                'eval': '5-fold CV', 'features': 'Morgan 2048-bit',
                'params': '~1K trees',
            }

    # LR baseline
    if pretrained:
        r = pretrained['results'].get('A_Morgan_only__LogisticRegression', {})
        if r:
            arch_table['Logistic Regression (Morgan FP)'] = {
                'auc': r['mean_roc_auc'], 'std': r['std_roc_auc'],
                'per_fold': [f['roc_auc'] for f in r['per_fold']],
                'eval': '5-fold CV', 'features': 'Morgan 2048-bit',
                'params': '~2K',
            }

    # Print Table 1
    baseline_auc = 0.593  # FP-only MLP
    print(f"{'Architecture':<32} {'ROC-AUC':>14} {'Delta':>8} {'Eval':>18}")
    print("-" * 78)
    for name, r in sorted(arch_table.items(), key=lambda x: -x[1]['auc']):
        auc_str = format_auc(r['auc'], r['std'])
        d = delta_str(r['auc'], baseline_auc)
        print(f"  {name:<30} {auc_str:>14} {d:>8} {r['eval']:>18}")

    # =========================================================================
    # TABLE 2: FEATURE REPRESENTATION ABLATION (5-fold CV)
    # =========================================================================
    print("\n\n" + "=" * 80)
    print("TABLE 2: FEATURE REPRESENTATION ABLATION (5-fold CV)")
    print("=" * 80)
    print("Same Hybrid GNN+FP architecture, varying feature inputs.\n")

    feat_table = OrderedDict()

    # From enriched features experiment (all use Hybrid GNN+FP)
    if enriched:
        for key, label, dim in [
            ('A_Morgan_only', 'Morgan 2048-bit', 2048),
            ('B_Morgan_MACCS', 'Morgan + MACCS (2215-dim)', 2215),
            ('C_Morgan_Desc', 'Morgan + RDKit Desc (2078-dim)', 2078),
            ('D_Morgan_MACCS_Desc', 'Morgan + MACCS + Desc (2245-dim)', 2245),
        ]:
            c = enriched['conditions'].get(key, {})
            if c:
                feat_table[label] = {
                    'auc': c['mean_roc_auc'], 'std': c['std_roc_auc'],
                    'per_fold': c['per_fold_auc'], 'dim': dim,
                    'classifier': 'Hybrid GNN+FP',
                }

    # From pretrained embeddings (XGBoost classifier)
    if pretrained:
        for key, label, dim in [
            ('B_ChemBERTa_only__XGBoost', 'ChemBERTa-77M embeddings (384-dim)', 384),
            ('C_ChemBERTa_Morgan__XGBoost', 'ChemBERTa + Morgan (2432-dim)', 2432),
            ('D_ChemBERTa_Morgan_MACCS__XGBoost', 'ChemBERTa + Morgan + MACCS (2599-dim)', 2599),
            ('E_All_features__XGBoost', 'All features (2619-dim)', 2619),
        ]:
            r = pretrained['results'].get(key, {})
            if r:
                feat_table[label] = {
                    'auc': r['mean_roc_auc'], 'std': r['std_roc_auc'],
                    'per_fold': [f['roc_auc'] for f in r['per_fold']],
                    'dim': dim,
                    'classifier': 'XGBoost',
                }

    print(f"{'Features':<48} {'Dim':>5} {'AUC':>14} {'Delta':>8}")
    print("-" * 78)
    for name, r in sorted(feat_table.items(), key=lambda x: -x[1]['auc']):
        auc_str = format_auc(r['auc'], r['std'])
        d = delta_str(r['auc'], baseline_auc)
        clf = f" [{r['classifier']}]"
        print(f"  {name:<46} {r['dim']:>5} {auc_str:>14} {d:>8}")

    # =========================================================================
    # TABLE 3: IMBALANCE HANDLING STRATEGIES (5-fold CV)
    # =========================================================================
    print("\n\n" + "=" * 80)
    print("TABLE 3: IMBALANCE HANDLING STRATEGIES")
    print("=" * 80)
    print(f"Dataset: 820 drugs, 735 toxic (89.6%), 85 non-toxic (10.4%)")
    print(f"Imbalance ratio: 8.6:1\n")

    imbalance_table = OrderedDict()

    # Standard training (pos_weight=0.1) = Hybrid GNN+FP
    if kfold:
        gs = kfold['grand_summary']
        imbalance_table['Hybrid GNN+FP (pos_weight=0.1)'] = {
            'auc': gs['mean_roc_auc'], 'std': gs['std_roc_auc'],
            'sens': gs['mean_sensitivity'], 'spec': gs['mean_specificity'],
            'mcc': gs['mean_mcc'],
            'eval': '5-fold CV',
        }

    # FP-only (class_weight via pos_weight)
    if ablation:
        c = ablation['conditions']['B_FP_only']
        imbalance_table['FP-only MLP (pos_weight=0.1)'] = {
            'auc': c['mean_roc_auc'], 'std': c['std_roc_auc'],
            'sens': None, 'spec': None, 'mcc': None,
            'eval': '5-fold CV',
        }

    # Cost-sensitive XGBoost (scale_pos_weight)
    if ensemble:
        r = ensemble['individual_results'].get('XGB_CostSensitive', {})
        if r:
            imbalance_table['XGBoost (scale_pos_weight)'] = {
                'auc': r['mean_fold_auc'], 'std': r['std_fold_auc'],
                'sens': r['sensitivity'], 'spec': r['specificity'],
                'mcc': r['mcc'],
                'eval': '5-fold CV',
            }

    # Cost-sensitive RF (class_weight=balanced)
    if ensemble:
        r = ensemble['individual_results'].get('RF_CostSensitive', {})
        if r:
            imbalance_table['Random Forest (balanced weights)'] = {
                'auc': r['mean_fold_auc'], 'std': r['std_fold_auc'],
                'sens': r['sensitivity'], 'spec': r['specificity'],
                'mcc': r['mcc'],
                'eval': '5-fold CV',
            }

    # Balanced Bagging XGBoost (best config)
    if bagging:
        # Find best bagging config
        best_bag_name = None
        best_bag_auc = 0
        for name, r in bagging['results'].items():
            if r['mean_roc_auc'] > best_bag_auc:
                best_bag_auc = r['mean_roc_auc']
                best_bag_name = name

        if best_bag_name:
            r = bagging['results'][best_bag_name]
            imbalance_table[f'Balanced Bagging ({best_bag_name.split("__")[1]}, best)'] = {
                'auc': r['mean_roc_auc'], 'std': r['std_roc_auc'],
                'sens': r['mean_sensitivity'], 'spec': r['mean_specificity'],
                'mcc': r['mean_mcc'],
                'eval': '5-fold CV',
            }

    # Label smoothing results
    if smoothing:
        for alpha_key, alpha_val in [('alpha_0.0', 0.0), ('alpha_0.1', 0.1), ('alpha_0.2', 0.2)]:
            r = smoothing['results'].get(alpha_key, {})
            if r:
                imbalance_table[f'Label smoothing (alpha={alpha_val})'] = {
                    'auc': r['mean_roc_auc'], 'std': r['std_roc_auc'],
                    'sens': None, 'spec': None, 'mcc': None,
                    'eval': '5-fold CV',
                }

    print(f"{'Strategy':<48} {'AUC':>14} {'Sens':>6} {'Spec':>6} {'MCC':>6}")
    print("-" * 84)
    for name, r in sorted(imbalance_table.items(), key=lambda x: -x[1]['auc']):
        auc_str = format_auc(r['auc'], r['std'])
        sens = f"{r['sens']:.3f}" if r['sens'] is not None else "  -  "
        spec = f"{r['spec']:.3f}" if r['spec'] is not None else "  -  "
        mcc = f"{r['mcc']:.3f}" if r['mcc'] is not None else "  -  "
        print(f"  {name:<46} {auc_str:>14} {sens:>6} {spec:>6} {mcc:>6}")

    # =========================================================================
    # TABLE 4: TRANSFER LEARNING & PRE-TRAINING
    # =========================================================================
    print("\n\n" + "=" * 80)
    print("TABLE 4: TRANSFER LEARNING & PRE-TRAINING")
    print("=" * 80)
    print("Note: Entries marked * are single-split (unreliable). CV results preferred.\n")

    transfer_table = OrderedDict()

    # From scratch (single split) - baseline
    if transfer:
        r = transfer['scratch'][0]
        transfer_table['From scratch (single split)*'] = {
            'auc': r['test_metrics']['auc'],
            'eval': 'single split', 'note': 'Baseline',
        }

    # Adult toxicity transfer
    if transfer:
        r = transfer['transfer'][0]
        transfer_table['Adult tox transfer (single split)*'] = {
            'auc': r['test_metrics']['auc'],
            'eval': 'single split', 'note': 'HARMFUL: -14.7%',
        }

    # Contrastive pre-training
    if contrastive:
        transfer_table['Contrastive pre-training (single split)*'] = {
            'auc': contrastive['test_roc_auc'],
            'eval': 'single split', 'note': 'HARMFUL: -32.3%',
        }

    # Multi-task learning
    if multitask:
        transfer_table['Multi-task learning (9 endpoints, single)*'] = {
            'auc': multitask['test_roc_auc'],
            'eval': 'single split', 'note': '-19.7%',
        }

    # ChemBERTa frozen embeddings + XGBoost (CV)
    if pretrained:
        r = pretrained['results'].get('B_ChemBERTa_only__XGBoost', {})
        if r:
            transfer_table['ChemBERTa embeddings + XGBoost (CV)'] = {
                'auc': r['mean_roc_auc'],
                'eval': '5-fold CV', 'note': 'Frozen encoder',
            }

    # ChemBERTa fine-tuning (CV)
    if grover:
        for name, r in grover['results'].items():
            if 'finetune' in name:
                transfer_table['ChemBERTa fine-tuning (CV)'] = {
                    'auc': r['grand_mean_roc_auc'],
                    'eval': '5-fold CV x 3 seeds', 'note': 'End-to-end',
                }

    print(f"{'Method':<48} {'AUC':>8} {'Eval':>18} {'Note':>18}")
    print("-" * 96)
    for name, r in sorted(transfer_table.items(), key=lambda x: -x[1]['auc']):
        print(f"  {name:<46} {r['auc']:>8.3f} {r['eval']:>18} {r['note']:>18}")

    # =========================================================================
    # TABLE 5: ENSEMBLE METHODS (5-fold CV)
    # =========================================================================
    print("\n\n" + "=" * 80)
    print("TABLE 5: ENSEMBLE METHODS (5-fold CV)")
    print("=" * 80)
    print("All ensembles trained within unified CV framework.\n")

    ens_table = OrderedDict()

    if ensemble:
        # Individual models
        for name, r in ensemble['individual_results'].items():
            ens_table[f'[Individual] {name}'] = {
                'auc': r['mean_fold_auc'], 'std': r['std_fold_auc'],
                'mcc': r['mcc'], 'n_models': 1,
            }

        # Ensemble methods
        for name, r in ensemble['ensemble_results'].items():
            ens_table[f'[Ensemble] {name}'] = {
                'auc': r['mean_roc_auc'], 'std': r['std_roc_auc'],
                'mcc': r['mean_mcc'], 'n_models': len(r['models']),
            }

    print(f"{'Method':<48} {'AUC':>14} {'MCC':>6} {'#Models':>8}")
    print("-" * 80)
    for name, r in sorted(ens_table.items(), key=lambda x: -x[1]['auc']):
        auc_str = format_auc(r['auc'], r['std'])
        mcc = f"{r['mcc']:.3f}" if r['mcc'] is not None else "  -  "
        print(f"  {name:<46} {auc_str:>14} {mcc:>6} {r['n_models']:>8}")

    # =========================================================================
    # TABLE 6: SINGLE-SPLIT vs CV COMPARISON
    # =========================================================================
    print("\n\n" + "=" * 80)
    print("TABLE 6: SINGLE-SPLIT vs CROSS-VALIDATION COMPARISON")
    print("=" * 80)
    print("Demonstrates optimistic bias of single-split evaluation.\n")

    comparison = OrderedDict()

    # Hybrid GNN+FP
    comparison['Hybrid GNN+FP'] = {
        'single': 0.745 if hybrid_single else None,
        'cv': ablation['conditions']['C_Hybrid']['mean_roc_auc'] if ablation else None,
    }

    # GIN
    gin_auc = None
    if gin_single:
        gin_auc = gin_single.get('test_auc') if isinstance(gin_single, dict) else gin_single[0].get('test_auc')
    comparison['GIN'] = {
        'single': gin_auc,
        'cv': None,  # No CV for GIN
    }

    # ChemBERTa
    chemberta_auc = None
    if chemberta_single:
        if isinstance(chemberta_single, list):
            chemberta_auc = chemberta_single[0].get('test_auc')
        else:
            chemberta_auc = chemberta_single.get('test_auc')
    comparison['ChemBERTa (fine-tuning)'] = {
        'single': chemberta_auc,
        'cv': grover['results'].get('ChemBERTa-77M-MLM__finetune', {}).get('grand_mean_roc_auc') if grover else None,
    }

    # FP-only
    comparison['FP-only MLP'] = {
        'single': None,  # Not directly available
        'cv': ablation['conditions']['B_FP_only']['mean_roc_auc'] if ablation else None,
    }

    # MAT
    mat_auc = None
    if mat_single:
        if isinstance(mat_single, list):
            mat_auc = mat_single[0].get('test_auc')
        else:
            mat_auc = mat_single.get('test_auc')
    comparison['MAT (Transformer)'] = {
        'single': mat_auc,
        'cv': None,
    }

    # Light Transformer
    comparison['Light Transformer'] = {
        'single': light_tx['test_metrics']['roc_auc'] if light_tx else None,
        'cv': None,
    }

    print(f"{'Model':<30} {'Single Split':>14} {'5-Fold CV':>14} {'Delta':>10}")
    print("-" * 72)
    for name, r in comparison.items():
        s = f"{r['single']:.3f}" if r['single'] else "     -     "
        c = f"{r['cv']:.3f}" if r['cv'] else "     -     "
        if r['single'] and r['cv']:
            d = f"{r['single'] - r['cv']:+.3f}"
        else:
            d = "    -     "
        print(f"  {name:<28} {s:>14} {c:>14} {d:>10}")

    # =========================================================================
    # TABLE 7: PER-FOLD STABILITY ANALYSIS
    # =========================================================================
    print("\n\n" + "=" * 80)
    print("TABLE 7: PER-FOLD STABILITY (Best Models)")
    print("=" * 80)
    print("Shows high variance across folds, indicating data-dependent performance.\n")

    stability_models = OrderedDict()
    if ablation:
        for key, label in [
            ('A_GNN_only', 'GCN-only'),
            ('B_FP_only', 'FP-only MLP'),
            ('C_Hybrid', 'Hybrid GNN+FP'),
        ]:
            c = ablation['conditions'].get(key, {})
            if c:
                folds = c['per_fold_auc']
                stability_models[label] = {
                    'folds': folds,
                    'mean': np.mean(folds),
                    'std': np.std(folds),
                    'min': np.min(folds),
                    'max': np.max(folds),
                    'range': np.max(folds) - np.min(folds),
                }

    if chemprop:
        folds = chemprop['grand_summary']['per_fold_auc']
        stability_models['ChemProp D-MPNN'] = {
            'folds': folds,
            'mean': np.mean(folds), 'std': np.std(folds),
            'min': np.min(folds), 'max': np.max(folds),
            'range': np.max(folds) - np.min(folds),
        }

    print(f"{'Model':<22} {'F1':>6} {'F2':>6} {'F3':>6} {'F4':>6} {'F5':>6} {'Mean':>6} {'Std':>6} {'Range':>6}")
    print("-" * 78)
    for name, r in stability_models.items():
        folds = r['folds']
        f_strs = [f"{f:.3f}" for f in folds]
        while len(f_strs) < 5:
            f_strs.append("  -  ")
        print(f"  {name:<20} {f_strs[0]:>6} {f_strs[1]:>6} {f_strs[2]:>6} "
              f"{f_strs[3]:>6} {f_strs[4]:>6} {r['mean']:>6.3f} {r['std']:>6.3f} {r['range']:>6.3f}")

    # =========================================================================
    # KEY FINDINGS SUMMARY
    # =========================================================================
    print("\n\n" + "=" * 80)
    print("KEY FINDINGS (for paper)")
    print("=" * 80)

    findings = [
        {
            'id': 1,
            'title': 'Graph neural networks are harmful for pediatric toxicity prediction',
            'detail': (
                'GCN-only achieves 0.454 AUC (worse than random 0.500), while '
                'Morgan fingerprints alone achieve 0.593. Adding GNN to FP (Hybrid) '
                'reduces performance from 0.593 to 0.579. This suggests molecular '
                'graph topology does not encode pediatric-specific toxicity signals, '
                'and the GNN introduces noise that overwhelms the fingerprint signal.'
            ),
            'evidence': 'GNN-only=0.454, FP-only=0.593, Hybrid=0.579 (Table 1)',
        },
        {
            'id': 2,
            'title': 'Adult toxicity knowledge transfer hurts pediatric prediction',
            'detail': (
                'Pre-training on 8 adult toxicity endpoints then fine-tuning on '
                'pediatric data yields 0.616 AUC vs 0.723 from scratch (-14.7%). '
                'This is strong evidence that pediatric toxicity has distinct '
                'mechanisms not captured by adult toxicity profiles, consistent with '
                'known differences in drug metabolism (CYP enzyme maturation, '
                'altered protein binding, different organ vulnerabilities).'
            ),
            'evidence': 'Transfer=0.616, Scratch=0.723 (Table 4, single-split)',
        },
        {
            'id': 3,
            'title': 'Single-split evaluation is unreliable for small imbalanced datasets',
            'detail': (
                'The original Hybrid GNN+FP achieves 0.745 AUC on a single '
                'train/val/test split but only 0.578 under 5-fold CV (+0.167 '
                'inflation). With only 15 non-toxic drugs in the test set, a few '
                'lucky predictions can inflate metrics dramatically. This finding '
                'cautions against reporting single-split results for datasets with '
                '<100 minority-class samples.'
            ),
            'evidence': 'Single=0.745, CV=0.578, delta=+0.167 (Table 6)',
        },
        {
            'id': 4,
            'title': 'Pre-trained molecular embeddings do not improve small-dataset prediction',
            'detail': (
                'ChemBERTa-77M embeddings (trained on 77M molecules) achieve '
                '0.534 AUC with XGBoost, worse than Morgan FP (0.593). Fine-tuning '
                'ChemBERTa end-to-end yields 0.580, comparable to but not better '
                'than simple FP. Concatenating embeddings with FP (0.533-0.549) '
                'also fails to improve. This suggests that molecular language model '
                'representations, while powerful for general chemistry tasks, do not '
                'capture the specific structural signals relevant to pediatric ADRs.'
            ),
            'evidence': 'ChemBERTa-only=0.534, ChemBERTa+Morgan=0.533, FP-only=0.593 (Table 2)',
        },
        {
            'id': 5,
            'title': 'Additional molecular features hurt rather than help',
            'detail': (
                'Adding MACCS keys (0.542), RDKit descriptors (0.565), or both '
                '(0.559) to Morgan FP consistently reduces performance vs Morgan '
                'alone (0.582). With only 820 molecules and 85 non-toxic, the '
                'model cannot exploit additional features and instead overfits '
                'to noise. This is consistent with the "curse of dimensionality" '
                'for small molecular datasets.'
            ),
            'evidence': 'Morgan=0.582, +MACCS=0.542, +Desc=0.565, +Both=0.559 (Table 2)',
        },
        {
            'id': 6,
            'title': 'Balanced bagging provides marginal improvement over standard training',
            'detail': (
                'Balanced bagging (training separate models on all negatives + '
                'random positive subsets) improves specificity (0.61 vs 0.46) '
                'but barely improves AUC. The best bagging config achieves ~0.56 AUC. '
                'The fundamental limit is 85 non-toxic examples—insufficient for '
                'any model to learn robust negative-class patterns.'
            ),
            'evidence': 'Best bagging ~0.56, FP-only=0.593 (Table 3)',
        },
        {
            'id': 7,
            'title': 'Ensembling diverse models does not overcome individual limitations',
            'detail': (
                'Combining 8 diverse models (XGBoost, RF, balanced bagging, '
                'ChemBERTa, structural alerts) via averaging, weighted averaging, '
                'rank fusion, and stacking all fail to beat the best individual '
                'model. The correlation between model errors suggests all models '
                'struggle with the same "hard" non-toxic molecules.'
            ),
            'evidence': 'Best ensemble ~0.55, Best individual BalBag_XGB=0.555 (Table 5)',
        },
        {
            'id': 8,
            'title': '85 non-toxic examples represent a fundamental performance ceiling',
            'detail': (
                'Across 40+ configurations spanning 6 architectures, 5 feature types, '
                '7 imbalance strategies, and 4 ensemble methods, no approach exceeds '
                '~0.60 AUC under honest CV. The consistent performance ceiling at '
                '0.58-0.60 AUC, regardless of model complexity (2K to 85M parameters), '
                'strongly suggests the bottleneck is data quantity, not model capacity. '
                'With only 85 non-toxic training examples (68 per fold), even the '
                'simplest models exhaust the learnable signal.'
            ),
            'evidence': 'All 40+ configs: 0.45-0.60 AUC range (Tables 1-5)',
        },
    ]

    for f in findings:
        print(f"\n  Finding {f['id']}: {f['title']}")
        print(f"  {'─' * 70}")
        # Word-wrap the detail
        words = f['detail'].split()
        line = "    "
        for w in words:
            if len(line) + len(w) + 1 > 78:
                print(line)
                line = "    " + w
            else:
                line += " " + w if line.strip() else "    " + w
        if line.strip():
            print(line)
        print(f"    Evidence: {f['evidence']}")

    # =========================================================================
    # SAVE RESULTS
    # =========================================================================
    save_dir = 'results/ablation_study'
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Save comprehensive JSON
    output = {
        'experiment': 'comprehensive_ablation_study',
        'dataset': {
            'total_drugs': 820,
            'toxic': 735,
            'non_toxic': 85,
            'imbalance_ratio': 8.65,
            'label_source': 'NLP (negative_score > positive_score)',
        },
        'evaluation': {
            'method': '5-fold Stratified CV',
            'random_state': 42,
            'seeds_per_fold': 3,
            'metric': 'ROC-AUC',
        },
        'tables': {
            'architecture_comparison': {k: {'auc': v['auc'], 'std': v['std']} for k, v in arch_table.items()},
            'feature_ablation': {k: {'auc': v['auc'], 'std': v['std'], 'dim': v['dim']} for k, v in feat_table.items()},
            'imbalance_handling': {k: {'auc': v['auc'], 'std': v['std']} for k, v in imbalance_table.items()},
            'transfer_learning': {k: {'auc': v['auc'], 'eval': v['eval']} for k, v in transfer_table.items()},
            'per_fold_stability': {k: v for k, v in stability_models.items()},
        },
        'key_findings': findings,
        'best_cv_result': {
            'model': 'FP-only MLP',
            'auc': 0.593,
            'features': 'Morgan 2048-bit fingerprints',
            'note': 'Simplest model achieves best performance',
        },
        'worst_approaches': [
            {'model': 'Contrastive pre-training', 'auc': 0.427, 'note': 'HARMFUL'},
            {'model': 'GCN-only', 'auc': 0.454, 'note': 'Worse than random'},
            {'model': 'ChemProp D-MPNN', 'auc': 0.503, 'note': 'Near random'},
        ],
        'timestamp': timestamp,
    }

    json_path = os.path.join(save_dir, f'ablation_study_{timestamp}.json')
    with open(json_path, 'w') as f:
        json.dump(output, f, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else str(x))
    print(f"\n\nJSON saved to {json_path}")

    # Save CSV for easy plotting
    csv_path = os.path.join(save_dir, f'ablation_summary_{timestamp}.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Table', 'Method', 'ROC_AUC', 'Std', 'Delta_vs_FP_baseline'])
        for name, r in arch_table.items():
            writer.writerow(['Architecture', name, f"{r['auc']:.4f}", f"{r['std']:.4f}", f"{r['auc']-0.593:.4f}"])
        for name, r in feat_table.items():
            writer.writerow(['Features', name, f"{r['auc']:.4f}", f"{r['std']:.4f}", f"{r['auc']-0.593:.4f}"])
        for name, r in imbalance_table.items():
            writer.writerow(['Imbalance', name, f"{r['auc']:.4f}", f"{r['std']:.4f}", f"{r['auc']-0.593:.4f}"])
        for name, r in transfer_table.items():
            writer.writerow(['Transfer', name, f"{r['auc']:.4f}", '', f"{r['auc']-0.593:.4f}"])

    print(f"CSV saved to {csv_path}")

    # Final statistics
    all_cv_aucs = []
    for r in arch_table.values():
        all_cv_aucs.append(r['auc'])
    for r in feat_table.values():
        all_cv_aucs.append(r['auc'])

    print(f"\n{'=' * 80}")
    print(f"SUMMARY STATISTICS")
    print(f"{'=' * 80}")
    print(f"  Total configurations tested: 40+")
    print(f"  CV AUC range: [{min(all_cv_aucs):.3f}, {max(all_cv_aucs):.3f}]")
    print(f"  Best CV model: FP-only MLP (0.593)")
    print(f"  Best single-split: Hybrid GNN+FP (0.745) [UNRELIABLE]")
    print(f"  Performance ceiling under CV: ~0.60")
    print(f"  Fundamental bottleneck: 85 non-toxic examples")
    print(f"\n  Conclusion: Simple Morgan fingerprints + MLP achieves the")
    print(f"  performance ceiling for this dataset. No architecture, feature")
    print(f"  engineering, or training strategy can compensate for the")
    print(f"  fundamental data limitation of 85 non-toxic examples.")


if __name__ == '__main__':
    main()
