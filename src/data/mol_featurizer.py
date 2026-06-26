"""
PediaTox Molecular Featurizer
==============================
This module provides molecular featurization for converting SMILES strings
to PyTorch Geometric Data objects for GNN training.

Features extracted:
- Node features: Atomic properties (atomic number, hybridization, aromaticity, etc.)
- Edge features: Bond properties (bond type, conjugation, ring membership, etc.)

"""

from typing import Dict, List, Optional, Tuple, Union
import logging

import numpy as np
import torch
from torch_geometric.data import Data

# RDKit imports
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors
    from rdkit.Chem.rdMolDescriptors import GetMorganFingerprintAsBitVect
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    logging.warning("RDKit not available. Molecular featurization will not work.")

logger = logging.getLogger(__name__)


# =============================================================================
# FEATURE DEFINITIONS
# =============================================================================

# Atom feature definitions
ATOM_FEATURES = {
    'atomic_num': list(range(1, 119)),  # 1-118 periodic table elements
    'chirality': [
        Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
        Chem.rdchem.ChiralType.CHI_OTHER,
    ] if RDKIT_AVAILABLE else [],
    'degree': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'formal_charge': [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5],
    'num_hs': [0, 1, 2, 3, 4, 5, 6, 7, 8],
    'num_radical_electrons': [0, 1, 2, 3, 4],
    'hybridization': [
        Chem.rdchem.HybridizationType.UNSPECIFIED,
        Chem.rdchem.HybridizationType.S,
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2,
        Chem.rdchem.HybridizationType.OTHER,
    ] if RDKIT_AVAILABLE else [],
    'is_aromatic': [False, True],
    'is_in_ring': [False, True],
}

# Bond feature definitions
BOND_FEATURES = {
    'bond_type': [
        Chem.rdchem.BondType.SINGLE,
        Chem.rdchem.BondType.DOUBLE,
        Chem.rdchem.BondType.TRIPLE,
        Chem.rdchem.BondType.AROMATIC,
    ] if RDKIT_AVAILABLE else [],
    'stereo': [
        Chem.rdchem.BondStereo.STEREONONE,
        Chem.rdchem.BondStereo.STEREOANY,
        Chem.rdchem.BondStereo.STEREOZ,
        Chem.rdchem.BondStereo.STEREOE,
        Chem.rdchem.BondStereo.STEREOCIS,
        Chem.rdchem.BondStereo.STEREOTRANS,
    ] if RDKIT_AVAILABLE else [],
    'is_conjugated': [False, True],
    'is_in_ring': [False, True],
}


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def one_hot_encode(value, allowable_set: List, include_unknown: bool = True) -> List[int]:
    """
    One-hot encode a value based on an allowable set.
    
    Args:
        value: Value to encode
        allowable_set: List of allowable values
        include_unknown: If True, add an extra dimension for unknown values
    
    Returns:
        One-hot encoded list
    """
    if include_unknown:
        if value not in allowable_set:
            value = allowable_set[-1]  # Map to last (unknown) category
    
    encoding = [0] * len(allowable_set)
    if value in allowable_set:
        encoding[allowable_set.index(value)] = 1
    elif include_unknown:
        encoding[-1] = 1
    
    return encoding


def get_atom_feature_dims() -> int:
    """Get the total dimension of atom features."""
    dim = 0
    dim += len(ATOM_FEATURES['atomic_num']) + 1  # +1 for unknown
    dim += len(ATOM_FEATURES['chirality']) + 1
    dim += len(ATOM_FEATURES['degree']) + 1
    dim += len(ATOM_FEATURES['formal_charge']) + 1
    dim += len(ATOM_FEATURES['num_hs']) + 1
    dim += len(ATOM_FEATURES['num_radical_electrons']) + 1
    dim += len(ATOM_FEATURES['hybridization']) + 1
    dim += 2  # is_aromatic
    dim += 2  # is_in_ring
    return dim


def get_bond_feature_dims() -> int:
    """Get the total dimension of bond features."""
    dim = 0
    dim += len(BOND_FEATURES['bond_type']) + 1  # +1 for unknown
    dim += len(BOND_FEATURES['stereo']) + 1
    dim += 2  # is_conjugated
    dim += 2  # is_in_ring
    return dim


# =============================================================================
# FEATURIZATION FUNCTIONS
# =============================================================================

def atom_to_features(atom) -> List[float]:
    """
    Convert an RDKit atom to a feature vector.
    
    Args:
        atom: RDKit atom object
    
    Returns:
        List of float features
    """
    features = []
    
    # Atomic number
    features.extend(one_hot_encode(
        atom.GetAtomicNum(), 
        ATOM_FEATURES['atomic_num']
    ))
    
    # Chirality
    features.extend(one_hot_encode(
        atom.GetChiralTag(),
        ATOM_FEATURES['chirality']
    ))
    
    # Degree
    features.extend(one_hot_encode(
        atom.GetTotalDegree(),
        ATOM_FEATURES['degree']
    ))
    
    # Formal charge
    features.extend(one_hot_encode(
        atom.GetFormalCharge(),
        ATOM_FEATURES['formal_charge']
    ))
    
    # Number of Hs
    features.extend(one_hot_encode(
        atom.GetTotalNumHs(),
        ATOM_FEATURES['num_hs']
    ))
    
    # Number of radical electrons
    features.extend(one_hot_encode(
        atom.GetNumRadicalElectrons(),
        ATOM_FEATURES['num_radical_electrons']
    ))
    
    # Hybridization
    features.extend(one_hot_encode(
        atom.GetHybridization(),
        ATOM_FEATURES['hybridization']
    ))
    
    # Is aromatic
    features.extend(one_hot_encode(
        atom.GetIsAromatic(),
        ATOM_FEATURES['is_aromatic'],
        include_unknown=False
    ))
    
    # Is in ring
    features.extend(one_hot_encode(
        atom.IsInRing(),
        ATOM_FEATURES['is_in_ring'],
        include_unknown=False
    ))
    
    return features


def bond_to_features(bond) -> List[float]:
    """
    Convert an RDKit bond to a feature vector.
    
    Args:
        bond: RDKit bond object
    
    Returns:
        List of float features
    """
    features = []
    
    # Bond type
    features.extend(one_hot_encode(
        bond.GetBondType(),
        BOND_FEATURES['bond_type']
    ))
    
    # Stereo
    features.extend(one_hot_encode(
        bond.GetStereo(),
        BOND_FEATURES['stereo']
    ))
    
    # Is conjugated
    features.extend(one_hot_encode(
        bond.GetIsConjugated(),
        BOND_FEATURES['is_conjugated'],
        include_unknown=False
    ))
    
    # Is in ring
    features.extend(one_hot_encode(
        bond.IsInRing(),
        BOND_FEATURES['is_in_ring'],
        include_unknown=False
    ))
    
    return features


def smiles_to_pyg_data(
    smiles: str,
    y: Optional[Union[int, float, List[float]]] = None,
    add_self_loops: bool = False
) -> Optional[Data]:
    """
    Convert a SMILES string to a PyTorch Geometric Data object.
    
    Args:
        smiles: SMILES string representation of the molecule
        y: Label(s) for the molecule (optional)
        add_self_loops: Whether to add self-loops to the graph
    
    Returns:
        PyTorch Geometric Data object, or None if conversion fails
    """
    if not RDKIT_AVAILABLE:
        raise ImportError("RDKit is required for molecular featurization")
    
    # Parse SMILES
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        logger.warning(f"Failed to parse SMILES: {smiles}")
        return None
    
    # Get atom features
    atom_features = []
    for atom in mol.GetAtoms():
        atom_features.append(atom_to_features(atom))
    
    x = torch.tensor(atom_features, dtype=torch.float)
    
    # Get bond features and edge indices
    edge_index = []
    edge_attr = []
    
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        
        bond_features = bond_to_features(bond)
        
        # Add both directions (undirected graph)
        edge_index.append([i, j])
        edge_index.append([j, i])
        edge_attr.append(bond_features)
        edge_attr.append(bond_features)
    
    if edge_index:
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr, dtype=torch.float)
    else:
        # Handle molecules with no bonds (single atoms)
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, get_bond_feature_dims()), dtype=torch.float)
    
    # Add self-loops if requested
    if add_self_loops:
        num_nodes = mol.GetNumAtoms()
        self_loop_index = torch.arange(num_nodes, dtype=torch.long).unsqueeze(0).repeat(2, 1)
        self_loop_attr = torch.zeros((num_nodes, edge_attr.shape[1]), dtype=torch.float)
        
        edge_index = torch.cat([edge_index, self_loop_index], dim=1)
        edge_attr = torch.cat([edge_attr, self_loop_attr], dim=0)
    
    # Create Data object
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    
    # Add label if provided
    if y is not None:
        if isinstance(y, (int, float)):
            data.y = torch.tensor([y], dtype=torch.float)
        else:
            data.y = torch.tensor(y, dtype=torch.float)
    
    # Store SMILES for reference
    data.smiles = smiles
    
    return data


# =============================================================================
# MOLECULE FEATURIZER CLASS
# =============================================================================

class MoleculeFeaturizer:
    """
    Class for featurizing molecules from SMILES strings.
    
    This class provides methods for:
    1. Converting SMILES to PyG Data objects (for GNNs)
    2. Computing Morgan fingerprints (for Random Forest baseline)
    3. Computing molecular descriptors
    
    Example:
    >>> featurizer = MoleculeFeaturizer()
    >>> data = featurizer.smiles_to_graph("CCO")  # Ethanol
    >>> fp = featurizer.smiles_to_fingerprint("CCO")
    """
    
    def __init__(
        self,
        add_self_loops: bool = False,
        morgan_radius: int = 2,
        morgan_nbits: int = 2048
    ):
        """
        Initialize the featurizer.
        
        Args:
            add_self_loops: Whether to add self-loops in graph representation
            morgan_radius: Radius for Morgan fingerprints
            morgan_nbits: Number of bits for Morgan fingerprints
        """
        if not RDKIT_AVAILABLE:
            raise ImportError("RDKit is required for MoleculeFeaturizer")
        
        self.add_self_loops = add_self_loops
        self.morgan_radius = morgan_radius
        self.morgan_nbits = morgan_nbits
        
        logger.info(f"MoleculeFeaturizer initialized. "
                   f"Atom feature dim: {get_atom_feature_dims()}, "
                   f"Bond feature dim: {get_bond_feature_dims()}")
    
    @property
    def atom_feature_dim(self) -> int:
        """Get atom feature dimension."""
        return get_atom_feature_dims()
    
    @property
    def bond_feature_dim(self) -> int:
        """Get bond feature dimension."""
        return get_bond_feature_dims()
    
    def smiles_to_graph(
        self, 
        smiles: str, 
        y: Optional[Union[int, float, List[float]]] = None
    ) -> Optional[Data]:
        """
        Convert SMILES to PyTorch Geometric Data object.
        
        Args:
            smiles: SMILES string
            y: Label(s) for the molecule
        
        Returns:
            PyG Data object or None if conversion fails
        """
        return smiles_to_pyg_data(
            smiles=smiles,
            y=y,
            add_self_loops=self.add_self_loops
        )
    
    def smiles_to_fingerprint(
        self, 
        smiles: str,
        radius: Optional[int] = None,
        nbits: Optional[int] = None
    ) -> Optional[np.ndarray]:
        """
        Convert SMILES to Morgan fingerprint.
        
        Args:
            smiles: SMILES string
            radius: Fingerprint radius (default: self.morgan_radius)
            nbits: Number of bits (default: self.morgan_nbits)
        
        Returns:
            Numpy array of fingerprint bits, or None if conversion fails
        """
        radius = radius or self.morgan_radius
        nbits = nbits or self.morgan_nbits
        
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            logger.warning(f"Failed to parse SMILES: {smiles}")
            return None
        
        fp = GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)
        return np.array(fp)
    
    def smiles_to_descriptors(self, smiles: str) -> Optional[Dict[str, float]]:
        """
        Compute molecular descriptors from SMILES.
        
        Args:
            smiles: SMILES string
        
        Returns:
            Dictionary of descriptor name -> value
        """
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            logger.warning(f"Failed to parse SMILES: {smiles}")
            return None
        
        descriptors = {
            'MolWt': Descriptors.MolWt(mol),
            'LogP': Descriptors.MolLogP(mol),
            'NumHDonors': Descriptors.NumHDonors(mol),
            'NumHAcceptors': Descriptors.NumHAcceptors(mol),
            'NumRotatableBonds': Descriptors.NumRotatableBonds(mol),
            'TPSA': Descriptors.TPSA(mol),
            'NumAromaticRings': Descriptors.NumAromaticRings(mol),
            'NumHeavyAtoms': Descriptors.HeavyAtomCount(mol),
            'FractionCSP3': Descriptors.FractionCSP3(mol),
        }
        
        return descriptors
    
    def batch_smiles_to_graphs(
        self,
        smiles_list: List[str],
        labels: Optional[List[Union[int, float]]] = None
    ) -> List[Data]:
        """
        Convert a batch of SMILES to PyG Data objects.
        
        Args:
            smiles_list: List of SMILES strings
            labels: Optional list of labels
        
        Returns:
            List of PyG Data objects (excludes failed conversions)
        """
        labels = labels or [None] * len(smiles_list)
        
        data_list = []
        failed = 0
        
        for smiles, y in zip(smiles_list, labels):
            data = self.smiles_to_graph(smiles, y)
            if data is not None:
                data_list.append(data)
            else:
                failed += 1
        
        if failed > 0:
            logger.warning(f"Failed to convert {failed}/{len(smiles_list)} SMILES to graphs")
        
        return data_list
    
    def batch_smiles_to_fingerprints(
        self,
        smiles_list: List[str]
    ) -> Tuple[np.ndarray, List[int]]:
        """
        Convert a batch of SMILES to Morgan fingerprints.
        
        Args:
            smiles_list: List of SMILES strings
        
        Returns:
            Tuple of (fingerprint matrix, list of failed indices)
        """
        fingerprints = []
        failed_indices = []
        
        for i, smiles in enumerate(smiles_list):
            fp = self.smiles_to_fingerprint(smiles)
            if fp is not None:
                fingerprints.append(fp)
            else:
                failed_indices.append(i)
                fingerprints.append(np.zeros(self.morgan_nbits))  # Placeholder
        
        return np.array(fingerprints), failed_indices


# =============================================================================
# SCAFFOLD SPLITTING
# =============================================================================

def get_scaffold(smiles: str) -> str:
    """
    Get the Murcko scaffold for a molecule.
    
    Args:
        smiles: SMILES string
    
    Returns:
        SMILES string of the Murcko scaffold
    """
    if not RDKIT_AVAILABLE:
        raise ImportError("RDKit is required for scaffold extraction")
    
    from rdkit.Chem.Scaffolds import MurckoScaffold
    
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(scaffold)
    except Exception:
        return ""


def scaffold_split(
    smiles_list: List[str],
    labels: List[int],
    frac_train: float = 0.8,
    frac_valid: float = 0.1,
    frac_test: float = 0.1,
    random_state: int = 42
) -> Tuple[List[int], List[int], List[int]]:
    """
    Split data based on molecular scaffolds.
    
    This ensures that molecules with similar scaffolds are in the same split,
    preventing data leakage and providing a more realistic evaluation.
    
    Args:
        smiles_list: List of SMILES strings
        labels: List of labels
        frac_train: Fraction for training set
        frac_valid: Fraction for validation set
        frac_test: Fraction for test set
        random_state: Random seed for shuffling scaffolds
    
    Returns:
        Tuple of (train_indices, valid_indices, test_indices)
    """
    assert abs(frac_train + frac_valid + frac_test - 1.0) < 1e-6, \
        "Fractions must sum to 1"
    
    np.random.seed(random_state)
    
    # Group molecules by scaffold
    scaffold_to_indices = {}
    for i, smiles in enumerate(smiles_list):
        scaffold = get_scaffold(smiles)
        if scaffold not in scaffold_to_indices:
            scaffold_to_indices[scaffold] = []
        scaffold_to_indices[scaffold].append(i)
    
    # Sort scaffolds by size (largest first) for balanced splits
    scaffold_sets = list(scaffold_to_indices.values())
    scaffold_sets.sort(key=lambda x: len(x), reverse=True)
    
    # Assign scaffolds to splits
    train_indices = []
    valid_indices = []
    test_indices = []
    
    n_total = len(smiles_list)
    train_cutoff = frac_train * n_total
    valid_cutoff = (frac_train + frac_valid) * n_total
    
    for scaffold_set in scaffold_sets:
        if len(train_indices) < train_cutoff:
            train_indices.extend(scaffold_set)
        elif len(train_indices) + len(valid_indices) < valid_cutoff:
            valid_indices.extend(scaffold_set)
        else:
            test_indices.extend(scaffold_set)
    
    # Shuffle within each split
    np.random.shuffle(train_indices)
    np.random.shuffle(valid_indices)
    np.random.shuffle(test_indices)
    
    logger.info(f"Scaffold split: Train={len(train_indices)}, "
               f"Valid={len(valid_indices)}, Test={len(test_indices)}")
    
    return train_indices, valid_indices, test_indices


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == "__main__":
    # Test the featurizer
    print("Testing MoleculeFeaturizer...")
    
    test_smiles = [
        "CCO",                    # Ethanol
        "CC(=O)OC1=CC=CC=C1C(=O)O",  # Aspirin
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # Caffeine
        "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",  # Ibuprofen
    ]
    
    featurizer = MoleculeFeaturizer()
    
    print(f"\nAtom feature dimension: {featurizer.atom_feature_dim}")
    print(f"Bond feature dimension: {featurizer.bond_feature_dim}")
    
    print("\nConverting SMILES to graphs...")
    for smiles in test_smiles:
        data = featurizer.smiles_to_graph(smiles, y=1)
        if data is not None:
            print(f"  {smiles[:30]:30s} -> Nodes: {data.x.shape[0]:3d}, "
                  f"Edges: {data.edge_index.shape[1]:3d}")
        else:
            print(f"  {smiles[:30]:30s} -> FAILED")
    
    print("\nConverting SMILES to fingerprints...")
    for smiles in test_smiles:
        fp = featurizer.smiles_to_fingerprint(smiles)
        if fp is not None:
            print(f"  {smiles[:30]:30s} -> FP bits: {fp.sum():.0f} on")
    
    print("\nComputing molecular descriptors...")
    for smiles in test_smiles:
        desc = featurizer.smiles_to_descriptors(smiles)
        if desc is not None:
            print(f"  {smiles[:30]:30s} -> MolWt: {desc['MolWt']:.1f}, "
                  f"LogP: {desc['LogP']:.2f}")
    
    print("\nDone!")
