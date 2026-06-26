#!/usr/bin/env python3
"""
Generate publication-quality figures for PediaTox ISEF paper.
All data is hardcoded from actual experimental results.
"""

import os
import sys
import json
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import seaborn as sns

# Set publication style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
})

# Project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'results', 'figures')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def fig1_performance_comparison():
    """
    Figure 1: Architecture comparison bar chart (single-split results).
    Shows all architectures tested, sorted by AUC. Highlights best and transfer learning.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    models = [
        'GNN+FP Hybrid\n(Ours)',
        'GIN',
        'Multi-Seed\nEnsemble',
        'Mol. Transformer',
        'Focal Loss',
        'GCN',
        'ChemBERTa',
        'Soft Labels',
        'Mixup',
        'Random Forest',
        'Self-Training',
        'Transfer Learning\n(Adult\u2192Ped)',
        'Multi-Task',
        'SMOTE',
        'Contrastive\nPre-train',
    ]

    aucs = [0.745, 0.70, 0.695, 0.68, 0.68, 0.672, 0.66, 0.66, 0.66, 0.65, 0.64, 0.616, 0.55, 0.50, 0.43]

    colors = []
    for i, m in enumerate(models):
        if i == 0:
            colors.append('#2ecc71')   # Best = green
        elif 'Transfer' in m:
            colors.append('#e74c3c')   # Transfer = red (key finding)
        elif aucs[i] < 0.5:
            colors.append('#e74c3c')   # Harmful = red
        elif aucs[i] < 0.65:
            colors.append('#e67e22')   # Weak = orange
        else:
            colors.append('#3498db')   # Decent = blue

    y_pos = np.arange(len(models))
    bars = ax.barh(y_pos, aucs, color=colors, edgecolor='white', linewidth=0.5, height=0.7)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(models, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('ROC-AUC')
    ax.set_title('Performance Comparison Across 15 Approaches', fontweight='bold')

    ax.axvline(x=0.5, color='gray', linestyle=':', linewidth=1, alpha=0.7, label='Random baseline')
    ax.axvline(x=0.745, color='#2ecc71', linestyle='--', linewidth=1.5, alpha=0.5)

    for bar, val in zip(bars, aucs):
        ax.text(val + 0.008, bar.get_y() + bar.get_height()/2, f'{val:.3f}',
                va='center', fontsize=8, fontweight='bold')

    # Annotation for transfer learning
    transfer_idx = models.index('Transfer Learning\n(Adult\u2192Ped)')
    ax.annotate('\u221214.7% vs scratch',
                xy=(aucs[transfer_idx], transfer_idx),
                xytext=(aucs[transfer_idx] + 0.08, transfer_idx - 1.5),
                arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=1.5),
                fontsize=8, fontweight='bold', color='#e74c3c')

    ax.set_xlim(0.35, 0.85)
    ax.legend(loc='lower right', fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig1_performance_comparison.png'), dpi=300, facecolor='white')
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig1_performance_comparison.pdf'), facecolor='white')
    plt.close()
    print("  Fig 1: Performance Comparison")


def fig2_transfer_learning():
    """
    Figure 2: Transfer Learning Comparison - THE key finding.
    Side-by-side showing scratch vs transfer.
    """
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))

    # (A) AUC comparison
    ax1 = axes[0]
    methods = ['Trained from\nScratch', 'Transfer Learning\n(Adult \u2192 Pediatric)']
    aucs = [0.723, 0.616]
    colors_bar = ['#2ecc71', '#e74c3c']

    bars = ax1.bar(methods, aucs, color=colors_bar, edgecolor='black', linewidth=1.5, width=0.5)

    for bar, val in zip(bars, aucs):
        ax1.text(bar.get_x() + bar.get_width()/2, val + 0.01, f'{val:.3f}',
                ha='center', va='bottom', fontsize=12, fontweight='bold')

    # Arrow showing delta
    ax1.annotate('', xy=(1, 0.62), xytext=(1, 0.72),
                arrowprops=dict(arrowstyle='<->', color='black', lw=2))
    ax1.text(1.35, 0.67, '\u221214.7%', fontsize=12, fontweight='bold', color='#e74c3c')

    ax1.set_ylabel('ROC-AUC')
    ax1.set_title('(A) Adult Transfer Learning HURTS\nPediatric Prediction', fontweight='bold')
    ax1.set_ylim(0.5, 0.80)
    ax1.axhline(y=0.5, color='gray', linestyle=':', linewidth=1, alpha=0.5)

    # (B) Metrics comparison
    ax2 = axes[1]
    metrics = ['AUC', 'Sensitivity', 'Specificity', 'F1']
    scratch_vals = [0.723, 0.981, 0.200, 0.938]
    transfer_vals = [0.616, 0.991, 0.067, 0.934]

    x = np.arange(len(metrics))
    width = 0.3

    b1 = ax2.bar(x - width/2, scratch_vals, width, label='From Scratch', color='#2ecc71', edgecolor='white')
    b2 = ax2.bar(x + width/2, transfer_vals, width, label='Transfer Learning', color='#e74c3c', edgecolor='white')

    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics)
    ax2.set_ylabel('Score')
    ax2.set_title('(B) Detailed Metric Comparison', fontweight='bold')
    ax2.legend(loc='lower left', fontsize=8)
    ax2.set_ylim(0, 1.1)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig2_transfer_learning.png'), dpi=300, facecolor='white')
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig2_transfer_learning.pdf'), facecolor='white')
    plt.close()
    print("  Fig 2: Transfer Learning Comparison")


def fig3_confusion_matrix():
    """
    Figure 3: Confusion matrix for best model (seed 123, 0.745 AUC).
    TP=108, TN=3, FP=12, FN=0. 100% sensitivity.
    """
    fig, ax = plt.subplots(figsize=(5, 4.5))

    cm = np.array([[3, 12],    # TN, FP
                   [0, 108]])  # FN, TP

    sns.heatmap(cm, annot=False, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Non-Toxic', 'Toxic'],
                yticklabels=['Non-Toxic', 'Toxic'],
                linewidths=2, linecolor='white',
                cbar_kws={'label': 'Count'})

    labels = [['TN\n3', 'FP\n12'],
              ['FN\n0', 'TP\n108']]
    for i in range(2):
        for j in range(2):
            color = 'white' if cm[i, j] > 50 else 'black'
            ax.text(j + 0.5, i + 0.5, labels[i][j],
                    ha='center', va='center', fontsize=13, fontweight='bold', color=color)

    ax.set_xlabel('Predicted', fontsize=11)
    ax.set_ylabel('Actual', fontsize=11)
    ax.set_title('Confusion Matrix (n=123)', fontweight='bold')

    metrics_text = 'Sensitivity: 100%  |  Specificity: 20.0%  |  F1: 94.7%  |  Precision: 90.0%'
    ax.text(0.5, -0.12, metrics_text, ha='center', va='top', transform=ax.transAxes, fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig3_confusion_matrix.png'), dpi=300, facecolor='white')
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig3_confusion_matrix.pdf'), facecolor='white')
    plt.close()
    print("  Fig 3: Confusion Matrix")


def fig4_toxicophore_enrichment():
    """
    Figure 4: Toxicophore enrichment analysis.
    From toxicophore_analysis.csv - enrichment ratios for 8 key patterns.
    """
    fig, ax = plt.subplots(figsize=(8, 4.5))

    patterns = [
        'Epoxide', 'Phosphate', 'Furan', 'Nitroso',
        'Quinone', 'Azide', 'Nitro-aromatic', 'Sulfonamide'
    ]
    enrichments = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 1.39, 1.24]
    toxic_counts = [5, 17, 28, 1, 1, 1, 12, 43]

    colors_bar = ['#c0392b' if e >= 5 else '#e67e22' for e in enrichments]

    bars = ax.bar(patterns, enrichments, color=colors_bar, edgecolor='black', linewidth=1)

    for bar, val, count in zip(bars, enrichments, toxic_counts):
        label = f'{val:.0f}x' if val >= 2 else f'{val:.1f}x'
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.2, label,
                ha='center', va='bottom', fontsize=9, fontweight='bold')
        ax.text(bar.get_x() + bar.get_width()/2, val/2, f'n={count}',
                ha='center', va='center', fontsize=7, color='white', fontweight='bold')

    ax.set_ylabel('Enrichment Ratio\n(Toxic / Non-Toxic)')
    ax.set_title('Toxicophore Enrichment in Pediatric-Toxic Drugs', fontweight='bold')
    ax.axhline(y=1.0, color='gray', linestyle='--', linewidth=1, label='No enrichment')

    tier1 = mpatches.Patch(color='#c0392b', label='Tier 1: Exclusively toxic (\u226510x)')
    tier2 = mpatches.Patch(color='#e67e22', label='Tier 2: Moderately enriched (1.2-1.4x)')
    ax.legend(handles=[tier1, tier2], loc='upper right', fontsize=8)

    ax.set_ylim(0, 12)
    plt.xticks(rotation=30, ha='right')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig4_toxicophore_enrichment.png'), dpi=300, facecolor='white')
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig4_toxicophore_enrichment.pdf'), facecolor='white')
    plt.close()
    print("  Fig 4: Toxicophore Enrichment")


def fig5_feature_ablation():
    """
    Figure 5: Feature ablation - single-split results.
    Shows GCN-only, FP-only baselines, and our Hybrid at 0.745.
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))

    models = ['GCN-only\n(Graph)', 'Random Forest\n(Morgan FP)', 'XGBoost\n(Morgan FP)', 'Hybrid GNN+FP\n(Ours)']
    aucs = [0.670, 0.654, 0.678, 0.745]
    colors_bar = ['#e74c3c', '#3498db', '#3498db', '#2ecc71']

    bars = ax.bar(models, aucs, color=colors_bar, edgecolor='black', linewidth=1.2, width=0.55)

    for bar, val in zip(bars, aucs):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.008, f'{val:.3f}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax.axhline(y=0.5, color='gray', linestyle=':', linewidth=1, label='Random baseline')

    # Annotation: improvement from combining
    ax.annotate('+10.0%\nvs best FP-only',
                xy=(3, 0.745), xytext=(2.2, 0.72),
                arrowprops=dict(arrowstyle='->', color='#2ecc71', lw=1.5),
                fontsize=9, fontweight='bold', color='#2ecc71')

    ax.set_ylabel('ROC-AUC')
    ax.set_title('Feature Ablation: Graph + Fingerprint Synergy', fontweight='bold')
    ax.set_ylim(0.5, 0.80)

    # Legend for bar colors
    graph_patch = mpatches.Patch(color='#e74c3c', label='Graph-only')
    fp_patch = mpatches.Patch(color='#3498db', label='Fingerprint-only')
    hybrid_patch = mpatches.Patch(color='#2ecc71', label='Hybrid (Ours)')
    ax.legend(handles=[graph_patch, fp_patch, hybrid_patch], loc='upper left', fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig5_feature_ablation.png'), dpi=300, facecolor='white')
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig5_feature_ablation.pdf'), facecolor='white')
    plt.close()
    print("  Fig 5: Feature Ablation")


def fig6_traffic_light():
    """
    Figure 6: Structural Alert Traffic Light System.
    Selected case studies from screening results.
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    drugs = [
        'Nifurtimox', 'Dantrolene', 'Colesevelam', 'Ixabepilone',
        'Tedizolid\nPhosphate', 'Dabrafenib', 'Tranylcypromine',
        'Fexinidazole', 'Propylthiouracil', 'Benztropine',
        'Propoxyphene', 'Brivaracetam'
    ]
    scores = [0.752, 0.752, 0.739, 0.739, 0.739, 0.713, 0.499, 0.482, 0.469, 0.285, 0.0004, 0.023]
    alerts_text = [
        'Furan + Nitro', 'Furan + Nitro', 'Epoxide', 'Epoxide',
        'Phosphate', 'Sulfonamide', '-', 'Nitro', '-', '-', '-', '-'
    ]
    true_labels = [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0]
    traffic = ['RED', 'RED', 'RED', 'RED', 'RED', 'RED', 'YELLOW', 'YELLOW', 'YELLOW', 'GREEN', 'GREEN', 'GREEN']

    colors_bar = []
    for t in traffic:
        if t == 'RED':
            colors_bar.append('#e74c3c')
        elif t == 'YELLOW':
            colors_bar.append('#f39c12')
        else:
            colors_bar.append('#27ae60')

    y_pos = np.arange(len(drugs))
    bars = ax.barh(y_pos, scores, color=colors_bar, edgecolor='white', linewidth=0.5, height=0.7)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(drugs, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('Combined Risk Score')
    ax.set_title('Structural Alert Screening System (Traffic Light)', fontweight='bold')

    for bar, score, alert, label in zip(bars, scores, alerts_text, true_labels):
        true_str = 'T' if label == 1 else 'NT'
        text = f'{score:.3f}  [{true_str}]'
        if alert != '-':
            text += f'  \u2022 {alert}'
        ax.text(max(score + 0.01, 0.02), bar.get_y() + bar.get_height()/2, text,
                va='center', fontsize=7)

    ax.axvline(x=0.5, color='gray', linestyle=':', linewidth=1, alpha=0.7)
    ax.set_xlim(0, 0.95)

    red_p = mpatches.Patch(color='#e74c3c', label='RED: High risk')
    yel_p = mpatches.Patch(color='#f39c12', label='YELLOW: Moderate risk')
    grn_p = mpatches.Patch(color='#27ae60', label='GREEN: Low risk')
    ax.legend(handles=[red_p, yel_p, grn_p], loc='lower right', fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig6_traffic_light.png'), dpi=300, facecolor='white')
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig6_traffic_light.pdf'), facecolor='white')
    plt.close()
    print("  Fig 6: Traffic Light System")


def fig7_data_imbalance():
    """
    Figure 7: Dataset overview - imbalance and splits.
    """
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))

    # (A) Donut chart
    ax1 = axes[0]
    sizes = [735, 85]
    labels = ['Toxic\n(735, 89.6%)', 'Non-Toxic\n(85, 10.4%)']
    colors_pie = ['#e74c3c', '#27ae60']
    explode = (0, 0.08)

    wedges, texts, autotexts = ax1.pie(sizes, explode=explode, labels=labels, colors=colors_pie,
                                        autopct='', startangle=90,
                                        wedgeprops=dict(width=0.65, edgecolor='white', linewidth=2))
    ax1.text(0, 0, '820\ndrugs', ha='center', va='center', fontsize=13, fontweight='bold')
    ax1.set_title('(A) Class Distribution', fontweight='bold', pad=10)

    # (B) Split sizes
    ax2 = axes[1]
    splits = ['Train\n(n=609)', 'Validation\n(n=88)', 'Test\n(n=123)']
    toxic = [546, 81, 108]
    non_toxic = [63, 7, 15]

    x = np.arange(len(splits))
    width = 0.3

    b1 = ax2.bar(x - width/2, toxic, width, label='Toxic', color='#e74c3c', edgecolor='white')
    b2 = ax2.bar(x + width/2, non_toxic, width, label='Non-Toxic', color='#27ae60', edgecolor='white')

    for bar in b1:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 5, str(int(h)),
                ha='center', fontsize=8, fontweight='bold')
    for bar in b2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 5, str(int(h)),
                ha='center', fontsize=8, fontweight='bold')

    ax2.set_ylabel('Number of Drugs')
    ax2.set_xticks(x)
    ax2.set_xticklabels(splits)
    ax2.set_title('(B) Dataset Splits', fontweight='bold')
    ax2.legend(loc='upper right', fontsize=8)
    ax2.set_ylim(0, 620)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig7_data_imbalance.png'), dpi=300, facecolor='white')
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig7_data_imbalance.pdf'), facecolor='white')
    plt.close()
    print("  Fig 7: Data Imbalance")


def fig9_enzyme_mechanism():
    """
    Figure 9: Phase I/Phase II enzyme mismatch diagram.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis('off')

    ax.text(5, 6.7, 'Pediatric Drug Metabolism: Phase I/Phase II Imbalance', ha='center',
            fontsize=12, fontweight='bold')

    ax.add_patch(FancyBboxPatch((0.5, 4.0), 4, 2, boxstyle="round,pad=0.1",
                                facecolor='#e74c3c', edgecolor='black', linewidth=2, alpha=0.3))
    ax.text(2.5, 5.6, 'Phase I: Bioactivation', ha='center', fontweight='bold', fontsize=10)
    ax.text(2.5, 5.1, 'CYP enzymes create reactive metabolites', ha='center', fontsize=8)
    ax.text(2.5, 4.6, 'Children: CYP2E1 active from birth', ha='center', fontsize=8, color='#e74c3c')
    ax.text(2.5, 4.2, '\u2192 MORE reactive metabolites', ha='center', fontsize=9,
            fontweight='bold', color='#e74c3c')

    ax.add_patch(FancyBboxPatch((5.5, 4.0), 4, 2, boxstyle="round,pad=0.1",
                                facecolor='#27ae60', edgecolor='black', linewidth=2, alpha=0.3))
    ax.text(7.5, 5.6, 'Phase II: Detoxification', ha='center', fontweight='bold', fontsize=10)
    ax.text(7.5, 5.1, 'UGT/GST conjugation eliminates toxins', ha='center', fontsize=8)
    ax.text(7.5, 4.6, 'Children: UGT1A1 at 1% of adult', ha='center', fontsize=8, color='#e74c3c')
    ax.text(7.5, 4.2, '\u2192 LESS detoxification', ha='center', fontsize=9,
            fontweight='bold', color='#e74c3c')

    ax.annotate('', xy=(5.4, 5.0), xytext=(4.6, 5.0),
                arrowprops=dict(arrowstyle='->', color='black', lw=2))

    ax.add_patch(FancyBboxPatch((1.5, 1.2), 7, 2.2, boxstyle="round,pad=0.1",
                                facecolor='#f39c12', edgecolor='black', linewidth=2, alpha=0.2))
    ax.text(5, 3.0, 'Result: Children Accumulate Reactive Metabolites', ha='center',
            fontweight='bold', fontsize=10)

    enriched = [
        'Epoxide (10x) \u2192 Epoxide hydrolase 25-50% of adult',
        'Furan (10x) \u2192 CYP2E1 bioactivation, age-dependent',
        'Phosphate (10x) \u2192 Immature renal clearance',
        'Nitroso (10x) \u2192 Neonatal reductase ~50% of adult',
    ]
    for i, text in enumerate(enriched):
        ax.text(5, 2.5 - i * 0.35, text, ha='center', fontsize=7.5, style='italic')

    ax.annotate('', xy=(5, 3.4), xytext=(5, 4.0),
                arrowprops=dict(arrowstyle='->', color='black', lw=2))

    ax.text(5, 0.6, 'This explains why adult toxicity models FAIL for children:\n'
            'different metabolic pathways \u2192 different toxicity mechanisms',
            ha='center', fontsize=9, style='italic',
            bbox=dict(boxstyle='round', facecolor='lightyellow', edgecolor='gray'))

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig9_enzyme_mechanism.png'), dpi=300, facecolor='white')
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig9_enzyme_mechanism.pdf'), facecolor='white')
    plt.close()
    print("  Fig 9: Enzyme Mechanism")


def fig10_adult_vs_pediatric():
    """
    Figure 10: Adult vs Pediatric performance comparison.
    Shows RF and ChemProp perform well on adult data but poorly on pediatric data.
    PediaTox is pediatric-only (no adult bar).
    """
    fig, ax = plt.subplots(figsize=(9, 5.5))

    # Only RF and ChemProp have adult+pediatric pair; PediaTox is pediatric-only
    models = ['Random Forest', 'ChemProp (D-MPNN)', 'PediaTox (Ours)']
    adult_aucs = [0.76, 0.80]  # Only for RF and ChemProp
    pediatric_aucs = [0.654, 0.503, 0.745]

    x = np.arange(len(models))
    width = 0.28

    # Adult bars only for first two models
    x_adult = x[:2]
    bars_adult = ax.bar(x_adult - width/2, adult_aucs, width, label='Adult Toxicity (UniTox)',
                        color='#3498db', edgecolor='black', linewidth=1)

    # Pediatric bars for all three
    ped_colors = ['#e67e22', '#e74c3c', '#2ecc71']
    bars_ped = []
    for i, (xi, val) in enumerate(zip(x, pediatric_aucs)):
        offset = width/2 if i < 2 else 0  # Center the PediaTox bar (no paired adult bar)
        bar = ax.bar(xi + offset, val, width, color=ped_colors[i], edgecolor='black', linewidth=1)
        bars_ped.append(bar[0])

    # Value labels for adult bars
    for bar, val in zip(bars_adult, adult_aucs):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.012, f'{val:.2f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold', color='#3498db')

    # Value labels for pediatric bars
    for bar, val in zip(bars_ped, pediatric_aucs):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.012, f'{val:.3f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')

    # Drop annotations between adult and pediatric bars
    ax.annotate('', xy=(0 + width/2, 0.66), xytext=(0 - width/2, 0.755),
                arrowprops=dict(arrowstyle='->', color='#c0392b', lw=2,
                                connectionstyle='arc3,rad=0.15'))
    ax.text(0 + 0.38, 0.69, '\u221214.0%', fontsize=10, fontweight='bold', color='#c0392b')

    ax.annotate('', xy=(1 + width/2, 0.51), xytext=(1 - width/2, 0.795),
                arrowprops=dict(arrowstyle='->', color='#c0392b', lw=2,
                                connectionstyle='arc3,rad=0.15'))
    ax.text(1 + 0.38, 0.63, '\u221237.1%', fontsize=10, fontweight='bold', color='#c0392b')

    ax.axhline(y=0.5, color='gray', linestyle=':', linewidth=1, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10, fontweight='bold')
    ax.set_ylabel('ROC-AUC', fontsize=11)
    ax.set_title('Adult vs. Pediatric Toxicity Prediction:\nExisting Models Fail on Pediatric Data', fontweight='bold', fontsize=13)
    ax.set_ylim(0.35, 0.90)

    # Custom legend with clear labels
    adult_patch = mpatches.Patch(color='#3498db', label='Adult Toxicity (UniTox benchmark)')
    ped_patch = mpatches.Patch(color='#e67e22', label='Pediatric Toxicity (same model)')
    ours_patch = mpatches.Patch(color='#2ecc71', label='PediaTox (pediatric-specific)')
    ax.legend(handles=[adult_patch, ped_patch, ours_patch], loc='upper right', fontsize=9,
              framealpha=0.95, edgecolor='gray')

    # Callout at bottom center, outside the bar area
    ax.text(0.5, -0.10, 'Adult models lose 14\u201337% performance on pediatric data \u2192 Children need dedicated tools',
            transform=ax.transAxes, fontsize=9, ha='center', va='top', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#fff3cd', edgecolor='#856404', alpha=0.9))

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig10_adult_vs_pediatric.png'), dpi=300, facecolor='white')
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig10_adult_vs_pediatric.pdf'), facecolor='white')
    plt.close()
    print("  Fig 10: Adult vs Pediatric Comparison")


def main():
    print("=" * 50)
    print("Generating PediaTox Paper Figures")
    print("=" * 50)
    print(f"Output: {OUTPUT_DIR}/\n")

    fig1_performance_comparison()
    fig2_transfer_learning()
    fig3_confusion_matrix()
    fig4_toxicophore_enrichment()
    fig5_feature_ablation()
    fig6_traffic_light()
    fig7_data_imbalance()
    fig9_enzyme_mechanism()
    fig10_adult_vs_pediatric()

    print(f"\nAll 9 figures saved to {OUTPUT_DIR}/")
    print("Formats: PNG (300 DPI) + PDF")


if __name__ == '__main__':
    main()
