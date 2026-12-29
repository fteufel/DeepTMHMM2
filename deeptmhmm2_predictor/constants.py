"""
Constants and static mappings for the DeepTMHMM 2 predictor.
Contains membrane type names, CRF configurations, and label translations.

Model checkpoint paths are managed by weights.py.
"""

from typing import List, Dict, Any

# Supported membrane type names and their indices in the model output
MEMBRANE_TYPE_NAMES: Dict[int, str] = {
    0: "Archaebacterial membrane",
    1: "Bacterial Gram-negative inner membrane",
    2: "Bacterial Gram-negative outer membrane",
    3: "Eukaryotic plasma membrane",
    4: "Mitochondrial inner membrane",
    5: "Endoplasmic reticulum membrane",
    6: "Thylakoid membrane",
    7: "Bacterial Gram-positive plasma membrane",
    8: "Golgi membrane",
    13: "Vesicle membrane",
    14: "Viral membrane",
    16: "Chloroplast outer membrane",
    17: "Mitochondrial outer membrane",
}

# Platt calibration parameters for supported membrane types (multi-label).
# The calibrated probability of class i is 1 / (1 + exp(-(A_i * p_i + B_i))) where p_i
# is the raw model probability; a class is predicted where the calibrated probability
# is at least CALIBRATION_CUTOFF. Fitted on pooled out-of-fold cross-validation
# validation predictions.
MEMBRANE_TYPE_PLATT_PARAMS: Dict[int, tuple] = {
    0: (7.3105, -5.4583),  # Archaebacterial membrane
    1: (5.9751, -3.1564),  # Bacterial Gram-negative inner membrane
    2: (8.0975, -5.3119),  # Bacterial Gram-negative outer membrane
    3: (7.8462, -3.3343),  # Eukaryotic plasma membrane
    4: (7.9980, -3.6678),  # Mitochondrial inner membrane
    5: (6.7484, -3.2135),  # Endoplasmic reticulum membrane
    6: (7.4749, -3.6745),  # Thylakoid membrane
    7: (5.2048, -3.5287),  # Bacterial Gram-positive plasma membrane
    8: (4.8708, -3.9205),  # Golgi membrane
    13: (6.4771, -4.3262),  # Vesicle membrane
    14: (6.6439, -4.8841),  # Viral membrane
    16: (7.6840, -6.3937),  # Chloroplast outer membrane
    17: (10.8585, -4.6456),  # Mitochondrial outer membrane
}

CALIBRATION_CUTOFF = 0.5

# Mapping from raw marginal probability indices to plotting categories
# 0: I/O (merged), 2: Signal, 3: Alpha, 4: Beta, 5: Reentrant, 6: Interfacial, 7: Transit
MARGINAL_CATEGORY_MAPPING: Dict[int, int] = {
    0: 0, 1: 0, # Sides
    2: 2,       # Signal
    3: 3,       # Alpha
    4: 4,       # Beta
    5: 5,       # Reentrant
    6: 6,       # Interfacial
    7: 7        # Transit
}

CRF_CONFIG: Dict[str, Any] = {
    'type_label_to_int': {
        'I': 0, 'S': 1, 'M': 2, 'M+S': 3, 'B': 4, 'M+R': 5, 'M+F': 6, 'M+R+F': 7, 'M+T': 8, 'T': 9
    },
    'maximum_segment_lengths': {
        'S': -1, '>': -1, 'M': 30, 'B': 15, 'R': -1, 'F': -1, 'Mab': 30, 'Mba': 30,
        'Bab': 15, 'Bba': 15, 'Raa': -1, 'Rbb': -1, 'Faa': -1, 'Fbb': -1
    },
    'minimum_segment_lengths': {
        'S': 10, '>': 5, 'M': 10, 'B': 5, 'R': 8, 'F': 5, 'Mab': 10, 'Mba': 10,
        'Bab': 5, 'Bba': 5, 'Raa': 8, 'Rbb': 8, 'Faa': 5, 'Fbb': 5
    },
    'use_start_end_transitions': True
}

MEMBRANE_TOPOLOGY_MAP: Dict[int, Dict[str, str]] = {
    0: {'a': 'A', 'b': 'a'}, # Archaebacterial membrane|cytoplasmic/extracellular
    1: {'a': 'C', 'b': 'c'}, # Bacterial Gram-negative inner membrane|cytoplasmic/periplasm
    2: {'b': 'D', 'a': 'd'}, # Bacterial Gram-negative outer membrane|periplasm/extracellular
    3: {'a': 'E', 'b': 'e'}, # Eukaryotic plasma membrane cytoplasmic side extracellular side
    4: {'a': 'G', 'b': 'g'}, # Mitochondrial inner membrane mitochondrial matrix intermembrane space
    5: {'a': 'H', 'b': 'h'}, # Endoplasmic reticulum membrane cytoplasmic side lumenal side
    6: {'a': 'J', 'b': 'j'}, # Thylakoid membrane stroma thylakoid space
    7: {'a': 'K', 'b': 'k'}, # Bacterial Gram-positive plasma membrane|cytoplasmic/periplasm
    8: {'a': 'L', 'b': 'l'}, # Golgi membrane cytoplasmic side lumenal side
    9: {'a': 'N', 'b': 'n'}, # Nuclear inner membrane nucleus matrix side intermembrane space
    10: {'a': 'Z', 'b': 'z'}, # Peroxisome membrane cytoplasmic side lumenal side
    11: {'a': 'P', 'b': 'p'}, # Endosome membrane cytoplasmic side lumenal side
    12: {'a': 'Q', 'b': 'q'}, # Vacuole membrane cytoplasmic side lumenal side
    13: {'a': 'T', 'b': 't'}, # Vesicle membrane cytoplasmic side lumenal side
    14: {'a': 'V', 'b': 'v'}, # Viral membrane intravirion side virion surface
    15: {'a': 'W', 'b': 'w'}, # Chloroplast inner membrane stroma intermembrane space
    16: {'b': 'X', 'a': 'x'}, # Chloroplast outer membrane cytoplasmic side(b) / intermembrane space(a)
    17: {'b': 'Y', 'a': 'y'}, # Mitochondrial outer membrane cytoplasmic side(b) / intermembrane space(a)
    18: {'a': '3', 'b': '4'}, # Lysosome membrane cytoplasmic side lumenal side
    19: {'a': '5', 'b': '6'}, # Nuclear outer membrane cytoplasmic side intermembrane space
    20: {'a': '7', 'b': '8'}, # Cytoplasmic granule membrane cytoplasmic side intermembrane space
}

MEMBRANE_REGION_NAMES: Dict[int, Dict[str, str]] = {
    0: {'a': 'Cytoplasmic', 'b': 'Extracellular'},
    1: {'a': 'Cytoplasmic', 'b': 'Periplasmic'},
    2: {'a': 'Extracellular', 'b': 'Periplasmic'},
    3: {'a': 'Cytoplasmic', 'b': 'Extracellular'},
    4: {'a': 'Mitochondrial matrix', 'b': 'Intermembrane space'},
    5: {'a': 'Cytoplasmic', 'b': 'Lumenal'},
    6: {'a': 'Stroma', 'b': 'Thylakoid space'},
    7: {'a': 'Cytoplasmic', 'b': 'Periplasmic'},
    8: {'a': 'Cytoplasmic', 'b': 'Lumenal'},
    9: {'a': 'Nucleus matrix', 'b': 'Intermembrane space'},
    10: {'a': 'Cytoplasmic', 'b': 'Lumenal'},
    11: {'a': 'Cytoplasmic', 'b': 'Lumenal'},
    12: {'a': 'Cytoplasmic', 'b': 'Lumenal'},
    13: {'a': 'Cytoplasmic', 'b': 'Lumenal'},
    14: {'a': 'Intravirion', 'b': 'Virion surface'},
    15: {'a': 'Stroma', 'b': 'Intermembrane space'},
    16: {'a': 'Intermembrane space', 'b': 'Cytoplasmic'},
    17: {'a': 'Intermembrane space', 'b': 'Cytoplasmic'},
    18: {'a': 'Cytoplasmic', 'b': 'Lumenal'},
    19: {'a': 'Cytoplasmic', 'b': 'Intermembrane space'},
    20: {'a': 'Cytoplasmic', 'b': 'Intermembrane space'},
}

# User-facing structural type mapping
DISPLAY_PROT_TYPE_MAPPING = {
    'M': 'Alpha TM',
    'M+S': 'Alpha TM + SP',
    'S': 'Globular + SP',
    'I': 'Globular',
    'B': 'Beta Barrel',
    'M+R': 'Alpha TM',
    'M+F': 'Alpha TM',
    'M+R+F': 'Alpha TM',
    'M+T': 'Alpha TM + TP',
    'T': 'Globular + TP'
}
