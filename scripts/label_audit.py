#!/usr/bin/env python3
"""
PediaTox Automated Label Audit
================================
Identifies ambiguous labels in the pediatric toxicity dataset and
re-assigns labels using stricter confidence thresholds.

Usage:
    python scripts/label_audit.py
    python scripts/label_audit.py --min_confidence 0.5
"""

import sys
import os
import json
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))


def audit_labels(data_dir: str, min_confidence: float = 0.5, min_margin: float = 0.3):
    """
    Audit labels and identify ambiguous cases.

    Args:
        data_dir: Path to processed data directory
        min_confidence: Minimum confidence threshold for label assignment
        min_margin: Minimum margin between neg/pos scores to keep label
    """
    print("=" * 70)
    print("PediaTox Label Quality Audit")
    print("=" * 70)

    # Load all splits
    dfs = {}
    for split in ['train', 'val', 'test']:
        path = os.path.join(data_dir, f'{split}.csv')
        if os.path.exists(path):
            dfs[split] = pd.read_csv(path)

    all_df = pd.concat(dfs.values(), ignore_index=True)

    print(f"\nTotal drugs: {len(all_df)}")
    print(f"  Toxic (y=1): {all_df['y_pediatric'].sum():.0f} ({all_df['y_pediatric'].mean()*100:.1f}%)")
    print(f"  Non-toxic (y=0): {(1 - all_df['y_pediatric']).sum():.0f}")

    # Analyze score distributions
    print(f"\nScore distributions:")
    toxic = all_df[all_df['y_pediatric'] == 1]
    nontoxic = all_df[all_df['y_pediatric'] == 0]

    print(f"  Toxic drugs:")
    print(f"    negative_score: mean={toxic['negative_score'].mean():.3f}, "
          f"median={toxic['negative_score'].median():.3f}")
    print(f"    positive_score: mean={toxic['positive_score'].mean():.3f}, "
          f"median={toxic['positive_score'].median():.3f}")

    print(f"  Non-toxic drugs:")
    print(f"    negative_score: mean={nontoxic['negative_score'].mean():.3f}, "
          f"median={nontoxic['negative_score'].median():.3f}")
    print(f"    positive_score: mean={nontoxic['positive_score'].mean():.3f}, "
          f"median={nontoxic['positive_score'].median():.3f}")

    # Compute margin
    all_df['margin'] = all_df['negative_score'] - all_df['positive_score']
    all_df['abs_margin'] = all_df['margin'].abs()
    all_df['confidence'] = all_df['abs_margin'] / (all_df['negative_score'] + all_df['positive_score'] + 1e-8)

    # Identify ambiguous drugs
    print(f"\n{'=' * 50}")
    print("AMBIGUOUS LABEL ANALYSIS")
    print(f"{'=' * 50}")

    # Low margin (close call between toxic and non-toxic)
    low_margin = all_df[all_df['abs_margin'] < min_margin]
    print(f"\nDrugs with abs(neg-pos) < {min_margin}: {len(low_margin)}")
    for _, row in low_margin.head(20).iterrows():
        print(f"  {row['drug_name']:<30} neg={row['negative_score']:.2f} pos={row['positive_score']:.2f} "
              f"y={int(row['y_pediatric'])} margin={row['margin']:.2f}")

    # Single sentence labels
    single_sentence = all_df[all_df['num_pediatric_sentences'] <= 1]
    print(f"\nDrugs with <= 1 pediatric sentence: {len(single_sentence)}")

    # Very low scores (near zero for both)
    low_info = all_df[(all_df['negative_score'] + all_df['positive_score']) < 0.5]
    print(f"Drugs with total score < 0.5: {len(low_info)}")

    # Apply stricter threshold
    print(f"\n{'=' * 50}")
    print(f"RELABELING WITH STRICTER THRESHOLD (margin >= {min_margin})")
    print(f"{'=' * 50}")

    # New labels: require minimum margin for confident labeling
    changed = []
    for idx, row in all_df.iterrows():
        old_label = int(row['y_pediatric'])
        neg = row['negative_score']
        pos = row['positive_score']
        margin = neg - pos

        # Stricter rule: need clear margin to assign toxic label
        if abs(margin) < min_margin:
            # Ambiguous case - check if should flip
            if old_label == 1 and margin < min_margin:
                # Was toxic but margin is too small -> consider flipping to non-toxic
                new_label = 0
                changed.append({
                    'drug_name': row['drug_name'],
                    'smiles': row['smiles'],
                    'old_label': old_label,
                    'new_label': new_label,
                    'negative_score': neg,
                    'positive_score': pos,
                    'margin': margin,
                    'reason': f'Margin {margin:.2f} < {min_margin}'
                })
            elif old_label == 0 and margin > -min_margin:
                # Was non-toxic but margin is also too small
                # Keep as non-toxic (conservative for safety)
                pass

    print(f"\nLabels that would change: {len(changed)}")
    if changed:
        changed_df = pd.DataFrame(changed)
        print(f"  Toxic -> Non-toxic: {len(changed_df[changed_df['old_label'] == 1])}")
        print(f"  Non-toxic -> Toxic: {len(changed_df[changed_df['old_label'] == 0])}")

        print(f"\nChanged drugs:")
        for _, row in changed_df.iterrows():
            print(f"  {row['drug_name']:<30} {row['old_label']} -> {row['new_label']} "
                  f"(neg={row['negative_score']:.2f}, pos={row['positive_score']:.2f}, "
                  f"margin={row['margin']:.2f})")

    # Create clean datasets
    print(f"\n{'=' * 50}")
    print("CREATING CLEAN DATASETS")
    print(f"{'=' * 50}")

    changed_drugs = {r['drug_name']: r['new_label'] for r in changed} if changed else {}

    for split, df in dfs.items():
        clean_df = df.copy()
        n_changed = 0
        for idx, row in clean_df.iterrows():
            if row['drug_name'] in changed_drugs:
                clean_df.at[idx, 'y_pediatric'] = changed_drugs[row['drug_name']]
                n_changed += 1

        output_path = os.path.join(data_dir, f'{split}_clean.csv')
        clean_df.to_csv(output_path, index=False)

        n_toxic = clean_df['y_pediatric'].sum()
        n_total = len(clean_df)
        print(f"  {split}_clean.csv: {n_total} drugs ({n_toxic:.0f} toxic, "
              f"{n_total - n_toxic:.0f} non-toxic, {n_changed} changed)")

    # New class distribution
    all_clean = pd.concat([pd.read_csv(os.path.join(data_dir, f'{s}_clean.csv')) for s in dfs.keys()],
                          ignore_index=True)

    print(f"\nOverall clean dataset:")
    print(f"  Total: {len(all_clean)}")
    print(f"  Toxic: {all_clean['y_pediatric'].sum():.0f} ({all_clean['y_pediatric'].mean()*100:.1f}%)")
    print(f"  Non-toxic: {(1 - all_clean['y_pediatric']).sum():.0f} ({(1-all_clean['y_pediatric']).mean()*100:.1f}%)")
    print(f"  Imbalance ratio: {all_clean['y_pediatric'].sum() / (1 - all_clean['y_pediatric']).sum():.1f}:1")

    # Compare
    print(f"\nComparison:")
    print(f"  Original: {all_df['y_pediatric'].sum():.0f} toxic / {(1-all_df['y_pediatric']).sum():.0f} non-toxic "
          f"({all_df['y_pediatric'].sum() / (1-all_df['y_pediatric']).sum():.1f}:1)")
    print(f"  Clean:    {all_clean['y_pediatric'].sum():.0f} toxic / {(1-all_clean['y_pediatric']).sum():.0f} non-toxic "
          f"({all_clean['y_pediatric'].sum() / max((1-all_clean['y_pediatric']).sum(), 1):.1f}:1)")

    # Save audit report
    report = {
        'audit_parameters': {
            'min_confidence': min_confidence,
            'min_margin': min_margin,
        },
        'original_distribution': {
            'total': len(all_df),
            'toxic': int(all_df['y_pediatric'].sum()),
            'non_toxic': int((1 - all_df['y_pediatric']).sum()),
        },
        'clean_distribution': {
            'total': len(all_clean),
            'toxic': int(all_clean['y_pediatric'].sum()),
            'non_toxic': int((1 - all_clean['y_pediatric']).sum()),
        },
        'changed_labels': changed,
        'n_ambiguous_low_margin': len(low_margin),
        'n_single_sentence': len(single_sentence),
        'timestamp': datetime.now().isoformat(),
    }

    report_path = os.path.join(data_dir, 'label_audit_report.json')
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)

    print(f"\nAudit report saved to {report_path}")
    return report


def main():
    parser = argparse.ArgumentParser(description='PediaTox Label Audit')
    parser.add_argument('--data_dir', type=str, default='data/processed')
    parser.add_argument('--min_confidence', type=float, default=0.5,
                        help='Minimum confidence for label assignment')
    parser.add_argument('--min_margin', type=float, default=0.3,
                        help='Minimum margin between neg/pos scores')
    args = parser.parse_args()

    audit_labels(args.data_dir, args.min_confidence, args.min_margin)


if __name__ == '__main__':
    main()
