"""
PediaTox Data Loader
=====================
This module provides data loading and pediatric filtering functionality 
for the UniTox dataset.

The core innovation is the "Pediatric Filter" which extracts pediatric-specific
toxicity labels from the raw GPT-4o summaries in UniTox.

"""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
from collections import Counter
import logging

import pandas as pd
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================================
# CONSTANTS: Keyword Dictionaries for Pediatric Filter
# =============================================================================

# Keywords indicating pediatric population mentions
PEDIATRIC_KEYWORDS = [
    # Direct pediatric terms
    'pediatric', 'paediatric', 'child', 'children', 'childhood',
    'infant', 'infancy', 'infantile',
    'neonate', 'neonatal', 'newborn',
    'juvenile', 'adolescent', 'teenager', 'teen',
    # Age-related terms
    'young', 'younger', 'youth',
    'age-related', 'age-dependent',
    # Developmental terms (critical for pediatric toxicity)
    'growth', 'growing', 'development', 'developmental',
    'maturation', 'maturing', 'immature',
    'bone growth', 'skeletal development', 'growth plate',
    'epiphyseal', 'cartilage development',
    # Specific pediatric age groups
    'preterm', 'premature', 'toddler',
    # Age specifications from FDA labels
    'years of age',
]

# Patterns to EXCLUDE from pediatric mentions (false positives)
# These terms contain pediatric keywords but refer to adult contexts
EXCLUSION_PATTERNS = [
    'child-pugh',       # Liver function classification (not pediatric)
    'child pugh',       # Alternate spelling
    'childbearing',     # Female reproductive capacity (not pediatric)
    'child bearing',    # Alternate spelling  
    'childhood cancer survivor',  # Historical reference, not current pediatric use
]

# Negative sentiment keywords indicating toxicity/risk
NEGATIVE_CONTEXT_KEYWORDS = [
    # Strong warnings
    'warning', 'warn', 'warned', 'caution', 'cautioned',
    'contraindicated', 'contraindication', 'avoid', 'avoided',
    'not recommended', 'should not', 'must not', 'do not use',
    'prohibited', 'forbidden',
    # Risk terms
    'risk', 'risks', 'risky', 'danger', 'dangerous',
    'hazard', 'hazardous', 'harm', 'harmful',
    'adverse', 'adverse effect', 'adverse event', 'adverse reaction',
    'side effect', 'toxicity', 'toxic',
    # Damage/injury terms
    'damage', 'damages', 'damaged', 'damaging',
    'injury', 'injuries', 'injure', 'injured',
    'impair', 'impaired', 'impairment',
    # Specific toxicity outcomes
    'death', 'fatal', 'fatality', 'mortality',
    'carcinogenic', 'mutagenic', 'teratogenic',
    'hepatotoxic', 'nephrotoxic', 'cardiotoxic', 'neurotoxic',
    'ototoxic', 'hematotoxic',
    # Concern expressions
    'concern', 'concerned', 'concerning',
    'unsafe', 'not safe', 'safety concern',
    'black box', 'boxed warning',
]

# Positive sentiment keywords indicating safety
POSITIVE_CONTEXT_KEYWORDS = [
    # Safety terms
    'safe', 'safely', 'safety', 'safe for use',
    'well-tolerated', 'well tolerated', 'tolerated well',
    'no adverse', 'no significant adverse',
    'no evidence of', 'no increased risk',
    # Approval/recommendation
    'approved', 'approval', 'indicated', 'indication',
    'recommended', 'recommendation', 'appropriate',
    'effective', 'efficacy', 'beneficial',
    # Absence of risk
    'without risk', 'no risk', 'minimal risk', 'low risk',
    'no harm', 'harmless', 'benign',
    'no toxicity', 'non-toxic', 'nontoxic',
]

# Toxicity endpoint keywords (from UniTox 8 endpoints)
TOXICITY_ENDPOINTS = {
    'cardiotoxicity': ['cardio', 'cardiac', 'heart', 'cardiovascular', 'arrhythmia', 
                       'qt prolongation', 'torsades', 'myocardial'],
    'hepatotoxicity': ['hepato', 'liver', 'hepatic', 'hepatotoxic', 'transaminase', 
                       'alt', 'ast', 'bilirubin', 'jaundice'],
    'nephrotoxicity': ['nephro', 'kidney', 'renal', 'nephrotoxic', 'creatinine', 
                       'glomerular', 'tubular'],
    'pulmonary': ['pulmonary', 'lung', 'respiratory', 'pneumonitis', 'fibrosis', 
                  'broncho', 'dyspnea'],
    'hematological': ['hematol', 'blood', 'bone marrow', 'anemia', 'thrombocytopenia',
                      'leukopenia', 'neutropenia', 'pancytopenia', 'hemolytic'],
    'dermatological': ['derma', 'skin', 'cutaneous', 'rash', 'stevens-johnson', 
                       'toxic epidermal', 'photosensitivity'],
    'ototoxicity': ['oto', 'ear', 'hearing', 'auditory', 'vestibular', 'tinnitus',
                    'hearing loss', 'deafness'],
    'infertility': ['fertil', 'reproductive', 'gonad', 'sperm', 'ovarian', 
                    'testicular', 'hormonal'],
}


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class PediatricAnnotation:
    """Stores pediatric-related annotation for a single drug."""
    drug_name: str
    smiles: Optional[str] = None
    
    # Pediatric label: 1 = toxic for pediatrics, 0 = safe/no mention, None = ambiguous
    y_pediatric: Optional[int] = None
    
    # Raw information
    has_pediatric_mention: bool = False
    pediatric_sentences: List[str] = field(default_factory=list)
    
    # Sentiment scores
    negative_score: float = 0.0
    positive_score: float = 0.0
    
    # Confidence level (0-1)
    confidence: float = 0.0
    
    # Original toxicity labels from UniTox
    original_labels: Dict[str, int] = field(default_factory=dict)
    
    # Raw summary text
    raw_summary: str = ""


@dataclass
class DatasetStatistics:
    """Statistics for the processed dataset."""
    total_drugs: int = 0
    drugs_with_smiles: int = 0
    drugs_with_pediatric_mention: int = 0
    
    # Label distribution
    pediatric_toxic: int = 0  # y_pediatric = 1
    pediatric_safe: int = 0   # y_pediatric = 0
    pediatric_ambiguous: int = 0  # y_pediatric = None
    
    # Keyword frequencies
    keyword_frequencies: Dict[str, int] = field(default_factory=dict)
    
    # Per-endpoint statistics
    endpoint_stats: Dict[str, Dict[str, int]] = field(default_factory=dict)


# =============================================================================
# PEDIATRIC FILTER
# =============================================================================

class PediatricFilter:
    """
    The Pediatric Filter extracts pediatric-specific toxicity labels from 
    UniTox drug summaries using keyword matching and sentiment analysis.
    
    Algorithm:
    1. Parse raw GPT-4o summaries from UniTox
    2. Extract sentences containing pediatric keywords
    3. Analyze sentiment of pediatric sentences
    4. Generate binary y_pediatric label based on context
    
    Example:
    >>> filter = PediatricFilter()
    >>> annotation = filter.process_summary(drug_name, summary_text, smiles)
    >>> print(annotation.y_pediatric)  # 0 or 1
    """
    
    def __init__(
        self,
        pediatric_keywords: List[str] = None,
        negative_keywords: List[str] = None,
        positive_keywords: List[str] = None,
        exclusion_patterns: List[str] = None,
        confidence_threshold: float = 0.3,
    ):
        """
        Initialize the Pediatric Filter.
        
        Args:
            pediatric_keywords: List of keywords to identify pediatric mentions
            negative_keywords: List of keywords indicating toxicity/risk
            positive_keywords: List of keywords indicating safety
            exclusion_patterns: List of patterns to exclude (false positives like 'child-pugh')
            confidence_threshold: Minimum confidence score to assign a label
        """
        self.pediatric_keywords = pediatric_keywords or PEDIATRIC_KEYWORDS
        self.negative_keywords = negative_keywords or NEGATIVE_CONTEXT_KEYWORDS
        self.positive_keywords = positive_keywords or POSITIVE_CONTEXT_KEYWORDS
        self.exclusion_patterns = exclusion_patterns or EXCLUSION_PATTERNS
        self.confidence_threshold = confidence_threshold
        
        # Compile regex patterns for efficiency
        self._compile_patterns()
        
        logger.info(f"PediatricFilter initialized with {len(self.pediatric_keywords)} "
                   f"pediatric keywords, {len(self.negative_keywords)} negative keywords, "
                   f"{len(self.positive_keywords)} positive keywords, "
                   f"{len(self.exclusion_patterns)} exclusion patterns")
    
    def _compile_patterns(self):
        """Compile regex patterns for keyword matching."""
        # Create pattern for pediatric keywords (case-insensitive)
        pediatric_pattern = '|'.join([
            rf'\b{re.escape(kw)}\b' for kw in self.pediatric_keywords
        ])
        self.pediatric_regex = re.compile(pediatric_pattern, re.IGNORECASE)
        
        # Create patterns for sentiment keywords
        negative_pattern = '|'.join([
            rf'\b{re.escape(kw)}\b' for kw in self.negative_keywords
        ])
        self.negative_regex = re.compile(negative_pattern, re.IGNORECASE)
        
        positive_pattern = '|'.join([
            rf'\b{re.escape(kw)}\b' for kw in self.positive_keywords
        ])
        self.positive_regex = re.compile(positive_pattern, re.IGNORECASE)
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitting on period, exclamation, question mark
        # Handle abbreviations like "Dr.", "vs.", etc.
        text = re.sub(r'\.(?=[A-Z])', '. ', text)  # Add space after period if followed by capital
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _extract_pediatric_sentences(self, text: str) -> List[str]:
        """Extract sentences that contain pediatric keywords, excluding false positives."""
        sentences = self._split_into_sentences(text)
        pediatric_sentences = []
        
        for sentence in sentences:
            sentence_lower = sentence.lower()
            
            # Skip if sentence contains exclusion patterns (e.g., "Child-Pugh")
            if any(excl in sentence_lower for excl in self.exclusion_patterns):
                continue
                
            if self.pediatric_regex.search(sentence):
                pediatric_sentences.append(sentence)
        
        return pediatric_sentences
    
    def _compute_sentiment_scores(self, sentences: List[str]) -> Tuple[float, float]:
        """
        Compute sentiment scores for a list of sentences.
        
        Returns:
            Tuple of (negative_score, positive_score)
        """
        if not sentences:
            return 0.0, 0.0
        
        total_negative = 0
        total_positive = 0
        
        for sentence in sentences:
            # Count keyword occurrences
            negative_matches = len(self.negative_regex.findall(sentence))
            positive_matches = len(self.positive_regex.findall(sentence))
            
            total_negative += negative_matches
            total_positive += positive_matches
        
        # Normalize by number of sentences
        n_sentences = len(sentences)
        negative_score = total_negative / n_sentences
        positive_score = total_positive / n_sentences
        
        return negative_score, positive_score
    
    def _determine_label(
        self, 
        negative_score: float, 
        positive_score: float,
        has_pediatric_mention: bool
    ) -> Tuple[Optional[int], float]:
        """
        Determine the pediatric toxicity label based on sentiment scores.
        
        Returns:
            Tuple of (label, confidence)
            label: 1 (toxic), 0 (safe), None (ambiguous)
        """
        if not has_pediatric_mention:
            # No pediatric mention - cannot determine pediatric-specific toxicity
            return None, 0.0
        
        # Compute net sentiment (negative - positive)
        net_score = negative_score - positive_score
        
        # Compute confidence as absolute difference
        total = negative_score + positive_score
        if total == 0:
            confidence = 0.0
        else:
            confidence = abs(net_score) / total
        
        # Determine label based on net sentiment
        if net_score > 0 and confidence >= self.confidence_threshold:
            return 1, confidence  # Pediatric toxic
        elif net_score < 0 and confidence >= self.confidence_threshold:
            return 0, confidence  # Pediatric safe
        else:
            # Ambiguous or low confidence
            # Default to toxic if there's any negative mention (conservative approach)
            if negative_score > 0:
                return 1, max(confidence, 0.1)
            return None, confidence
    
    def process_summary(
        self, 
        drug_name: str, 
        summary_text: str,
        smiles: Optional[str] = None,
        original_labels: Optional[Dict[str, int]] = None
    ) -> PediatricAnnotation:
        """
        Process a single drug summary and extract pediatric annotation.
        
        Args:
            drug_name: Name of the drug
            summary_text: Raw GPT-4o summary from UniTox
            smiles: SMILES string of the drug (optional)
            original_labels: Original UniTox toxicity labels (optional)
        
        Returns:
            PediatricAnnotation object with extracted information
        """
        # Extract pediatric sentences
        pediatric_sentences = self._extract_pediatric_sentences(summary_text)
        has_pediatric_mention = len(pediatric_sentences) > 0
        
        # Compute sentiment scores
        negative_score, positive_score = self._compute_sentiment_scores(pediatric_sentences)
        
        # Determine label and confidence
        y_pediatric, confidence = self._determine_label(
            negative_score, positive_score, has_pediatric_mention
        )
        
        return PediatricAnnotation(
            drug_name=drug_name,
            smiles=smiles,
            y_pediatric=y_pediatric,
            has_pediatric_mention=has_pediatric_mention,
            pediatric_sentences=pediatric_sentences,
            negative_score=negative_score,
            positive_score=positive_score,
            confidence=confidence,
            original_labels=original_labels or {},
            raw_summary=summary_text
        )
    
    def process_batch(
        self, 
        summaries: Dict[str, str],
        smiles_dict: Optional[Dict[str, str]] = None,
        labels_dict: Optional[Dict[str, Dict[str, int]]] = None
    ) -> List[PediatricAnnotation]:
        """
        Process a batch of drug summaries.
        
        Args:
            summaries: Dict mapping drug names to summary texts
            smiles_dict: Dict mapping drug names to SMILES strings
            labels_dict: Dict mapping drug names to original labels
        
        Returns:
            List of PediatricAnnotation objects
        """
        smiles_dict = smiles_dict or {}
        labels_dict = labels_dict or {}
        
        annotations = []
        for drug_name, summary in summaries.items():
            annotation = self.process_summary(
                drug_name=drug_name,
                summary_text=summary,
                smiles=smiles_dict.get(drug_name),
                original_labels=labels_dict.get(drug_name, {})
            )
            annotations.append(annotation)
        
        return annotations


# =============================================================================
# UNITOX DATA LOADER
# =============================================================================

class UniToxDataLoader:
    """
    Data loader for UniTox dataset with pediatric filtering.
    
    This class handles:
    1. Loading raw UniTox data (CSV and JSON)
    2. Applying the Pediatric Filter
    3. Computing dataset statistics
    4. Exporting processed data
    
    Example:
    >>> loader = UniToxDataLoader("/path/to/UniTox")
    >>> loader.load_data()
    >>> stats = loader.get_statistics()
    >>> print(f"Pediatric toxic drugs: {stats.pediatric_toxic}")
    """
    
    def __init__(
        self, 
        data_dir: Union[str, Path],
        pediatric_filter: Optional[PediatricFilter] = None
    ):
        """
        Initialize the data loader.
        
        Args:
            data_dir: Path to UniTox data directory
            pediatric_filter: Optional custom PediatricFilter instance
        """
        self.data_dir = Path(data_dir)
        self.pediatric_filter = pediatric_filter or PediatricFilter()
        
        # Data storage
        self.raw_df: Optional[pd.DataFrame] = None
        self.summaries: Dict[str, str] = {}
        self.annotations: List[PediatricAnnotation] = []
        self.statistics: Optional[DatasetStatistics] = None
        
        # File paths
        self.csv_path = self.data_dir / "UniTox.csv"
        self.benchmark_csv_path = self.data_dir / "UniTox-Small-Molecule-Benchmark.csv"
        self.json_path = self.data_dir / "unitox_general_summaries.json"
        
        logger.info(f"UniToxDataLoader initialized with data_dir: {self.data_dir}")
    
    def _validate_paths(self):
        """Validate that required data files exist."""
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")
        
        # Check for CSV files
        csv_exists = self.csv_path.exists() or self.benchmark_csv_path.exists()
        if not csv_exists:
            logger.warning(f"No UniTox CSV found in {self.data_dir}. "
                          f"Looking for: {self.csv_path.name} or {self.benchmark_csv_path.name}")
        
        # Check for JSON summaries
        if not self.json_path.exists():
            logger.warning(f"Summary JSON not found: {self.json_path}. "
                          f"Pediatric filtering will use CSV data if available.")
    
    def load_csv(self) -> pd.DataFrame:
        """Load UniTox CSV data."""
        if self.csv_path.exists():
            logger.info(f"Loading {self.csv_path}")
            df = pd.read_csv(self.csv_path)
        elif self.benchmark_csv_path.exists():
            logger.info(f"Loading {self.benchmark_csv_path}")
            df = pd.read_csv(self.benchmark_csv_path)
        else:
            raise FileNotFoundError("No UniTox CSV file found")
        
        logger.info(f"Loaded {len(df)} drugs from CSV")
        return df
    
    def load_json_summaries(self) -> Dict[str, str]:
        """Load JSON summaries."""
        if not self.json_path.exists():
            logger.warning(f"JSON summaries not found at {self.json_path}")
            return {}
        
        logger.info(f"Loading {self.json_path}")
        with open(self.json_path, 'r') as f:
            data = json.load(f)
        
        # The JSON structure may vary - handle different formats
        summaries = {}
        if isinstance(data, dict):
            for drug_name, content in data.items():
                if isinstance(content, str):
                    summaries[drug_name] = content
                elif isinstance(content, dict):
                    # Look for summary field
                    summary = content.get('summary', content.get('text', str(content)))
                    summaries[drug_name] = summary
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    drug_name = item.get('drug_name', item.get('name', ''))
                    summary = item.get('summary', item.get('text', ''))
                    if drug_name:
                        summaries[drug_name] = summary
        
        logger.info(f"Loaded {len(summaries)} summaries from JSON")
        return summaries
    
    def load_data(self) -> None:
        """Load all UniTox data."""
        self._validate_paths()
        
        # Load CSV
        try:
            self.raw_df = self.load_csv()
        except FileNotFoundError as e:
            logger.error(f"Failed to load CSV: {e}")
            self.raw_df = pd.DataFrame()
        
        # Load JSON summaries
        self.summaries = self.load_json_summaries()
        
        # If no JSON summaries, try to use text columns from CSV
        if not self.summaries and self.raw_df is not None:
            logger.info("No JSON summaries found, extracting from CSV columns")
            self._extract_summaries_from_csv()
    
    def _extract_summaries_from_csv(self) -> None:
        """Extract summary-like text from CSV columns."""
        if self.raw_df is None or self.raw_df.empty:
            return
        
        # Look for text columns that might contain summaries
        text_columns = [col for col in self.raw_df.columns 
                       if 'summary' in col.lower() or 'text' in col.lower() 
                       or 'description' in col.lower()]
        
        if not text_columns:
            # Fallback: concatenate all toxicity-related text columns
            text_columns = [col for col in self.raw_df.columns 
                           if 'toxicity' in col.lower() and 
                           self.raw_df[col].dtype == 'object']
        
        if text_columns:
            logger.info(f"Using columns for summary extraction: {text_columns}")
            # Get drug name column
            name_col = None
            for col in ['drug_name', 'name', 'Drug', 'drug']:
                if col in self.raw_df.columns:
                    name_col = col
                    break
            
            if name_col:
                for _, row in self.raw_df.iterrows():
                    drug_name = row[name_col]
                    summary_parts = [str(row[col]) for col in text_columns 
                                   if pd.notna(row[col])]
                    self.summaries[drug_name] = ' '.join(summary_parts)
    
    def apply_pediatric_filter(self) -> List[PediatricAnnotation]:
        """Apply the Pediatric Filter to all summaries."""
        if not self.summaries:
            logger.warning("No summaries available for filtering")
            return []
        
        # Prepare SMILES dict from DataFrame
        smiles_dict = {}
        if self.raw_df is not None:
            smiles_col = None
            for col in ['smiles', 'SMILES', 'canonical_smiles']:
                if col in self.raw_df.columns:
                    smiles_col = col
                    break
            
            name_col = None
            for col in ['drug_name', 'name', 'Drug', 'drug']:
                if col in self.raw_df.columns:
                    name_col = col
                    break
            
            if smiles_col and name_col:
                for _, row in self.raw_df.iterrows():
                    if pd.notna(row[smiles_col]):
                        smiles_dict[row[name_col]] = row[smiles_col]
        
        # Prepare original labels dict
        labels_dict = {}
        if self.raw_df is not None:
            toxicity_cols = [col for col in self.raw_df.columns 
                           if 'toxicity' in col.lower() and 
                           ('binary' in col.lower() or 'rating' in col.lower())]
            
            name_col = None
            for col in ['drug_name', 'name', 'Drug', 'drug']:
                if col in self.raw_df.columns:
                    name_col = col
                    break
            
            if toxicity_cols and name_col:
                for _, row in self.raw_df.iterrows():
                    drug_name = row[name_col]
                    labels = {}
                    for col in toxicity_cols:
                        if pd.notna(row[col]):
                            labels[col] = int(row[col])
                    labels_dict[drug_name] = labels
        
        # Apply filter
        logger.info(f"Applying Pediatric Filter to {len(self.summaries)} summaries...")
        self.annotations = self.pediatric_filter.process_batch(
            summaries=self.summaries,
            smiles_dict=smiles_dict,
            labels_dict=labels_dict
        )
        
        logger.info(f"Pediatric filtering complete. {len(self.annotations)} drugs processed.")
        return self.annotations
    
    def compute_statistics(self) -> DatasetStatistics:
        """Compute dataset statistics."""
        stats = DatasetStatistics()
        
        # Total drugs
        stats.total_drugs = len(self.annotations)
        
        # Count drugs with SMILES
        stats.drugs_with_smiles = sum(1 for a in self.annotations if a.smiles is not None)
        
        # Count pediatric mentions
        stats.drugs_with_pediatric_mention = sum(
            1 for a in self.annotations if a.has_pediatric_mention
        )
        
        # Count labels
        for annotation in self.annotations:
            if annotation.y_pediatric == 1:
                stats.pediatric_toxic += 1
            elif annotation.y_pediatric == 0:
                stats.pediatric_safe += 1
            else:
                stats.pediatric_ambiguous += 1
        
        # Keyword frequencies
        keyword_counter = Counter()
        for annotation in self.annotations:
            for sentence in annotation.pediatric_sentences:
                # Count pediatric keywords in sentence
                for kw in self.pediatric_filter.pediatric_keywords:
                    if re.search(rf'\b{re.escape(kw)}\b', sentence, re.IGNORECASE):
                        keyword_counter[kw] += 1
        stats.keyword_frequencies = dict(keyword_counter.most_common(20))
        
        self.statistics = stats
        return stats
    
    def get_statistics(self) -> DatasetStatistics:
        """Get or compute dataset statistics."""
        if self.statistics is None:
            self.compute_statistics()
        return self.statistics
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert annotations to a pandas DataFrame."""
        if not self.annotations:
            return pd.DataFrame()
        
        records = []
        for annotation in self.annotations:
            record = {
                'drug_name': annotation.drug_name,
                'smiles': annotation.smiles,
                'y_pediatric': annotation.y_pediatric,
                'has_pediatric_mention': annotation.has_pediatric_mention,
                'num_pediatric_sentences': len(annotation.pediatric_sentences),
                'negative_score': annotation.negative_score,
                'positive_score': annotation.positive_score,
                'confidence': annotation.confidence,
            }
            # Add original labels
            for key, value in annotation.original_labels.items():
                record[f'original_{key}'] = value
            
            records.append(record)
        
        return pd.DataFrame(records)
    
    def save_processed_data(self, output_path: Union[str, Path]) -> None:
        """Save processed annotations to CSV."""
        df = self.to_dataframe()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        logger.info(f"Saved processed data to {output_path}")
    
    def print_statistics(self) -> None:
        """Print dataset statistics."""
        stats = self.get_statistics()
        
        print("\n" + "="*60)
        print("PediaTox Dataset Statistics")
        print("="*60)
        print(f"\nTotal drugs processed: {stats.total_drugs}")
        print(f"Drugs with SMILES: {stats.drugs_with_smiles}")
        print(f"Drugs with pediatric mention: {stats.drugs_with_pediatric_mention}")
        
        print(f"\n--- Pediatric Label Distribution ---")
        print(f"Pediatric TOXIC (y=1):     {stats.pediatric_toxic:4d} "
              f"({100*stats.pediatric_toxic/max(1, stats.total_drugs):.1f}%)")
        print(f"Pediatric SAFE (y=0):      {stats.pediatric_safe:4d} "
              f"({100*stats.pediatric_safe/max(1, stats.total_drugs):.1f}%)")
        print(f"Pediatric AMBIGUOUS (y=?): {stats.pediatric_ambiguous:4d} "
              f"({100*stats.pediatric_ambiguous/max(1, stats.total_drugs):.1f}%)")
        
        if stats.keyword_frequencies:
            print(f"\n--- Top Pediatric Keywords Found ---")
            for kw, count in list(stats.keyword_frequencies.items())[:10]:
                print(f"  {kw}: {count}")
        
        # Class imbalance ratio
        if stats.pediatric_toxic > 0 and stats.pediatric_safe > 0:
            imbalance_ratio = max(stats.pediatric_toxic, stats.pediatric_safe) / \
                             min(stats.pediatric_toxic, stats.pediatric_safe)
            print(f"\nClass imbalance ratio: {imbalance_ratio:.2f}:1")
            majority_class = "TOXIC" if stats.pediatric_toxic > stats.pediatric_safe else "SAFE"
            print(f"Majority class: {majority_class}")
        
        print("="*60 + "\n")


# =============================================================================
# MAIN FUNCTION
# =============================================================================

def main():
    """
    Main function to run the data loading and pediatric filtering pipeline.
    
    Usage:
        python data_loader.py --data_dir /path/to/UniTox --output_dir /path/to/output
    """
    import argparse
    
    parser = argparse.ArgumentParser(
        description="PediaTox Data Loader - Extract pediatric toxicity labels from UniTox"
    )
    parser.add_argument(
        '--data_dir', 
        type=str, 
        required=True,
        help='Path to UniTox data directory'
    )
    parser.add_argument(
        '--output_dir', 
        type=str, 
        default='./data/processed',
        help='Path to output directory for processed data'
    )
    parser.add_argument(
        '--confidence_threshold',
        type=float,
        default=0.3,
        help='Minimum confidence threshold for label assignment'
    )
    
    args = parser.parse_args()
    
    # Initialize filter and loader
    pediatric_filter = PediatricFilter(confidence_threshold=args.confidence_threshold)
    loader = UniToxDataLoader(data_dir=args.data_dir, pediatric_filter=pediatric_filter)
    
    # Load data
    print("Loading UniTox data...")
    loader.load_data()
    
    # Apply pediatric filter
    print("Applying Pediatric Filter...")
    loader.apply_pediatric_filter()
    
    # Print statistics
    loader.print_statistics()
    
    # Save processed data
    output_path = Path(args.output_dir) / "pediatric_labels.csv"
    loader.save_processed_data(output_path)
    
    print(f"\nProcessed data saved to: {output_path}")
    print("Done!")


if __name__ == "__main__":
    main()
