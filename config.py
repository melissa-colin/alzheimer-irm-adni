"""Chemins et constantes partagés par tout le projet."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

RACINE = Path(__file__).resolve().parent
DATA = RACINE / "data"
RAW = DATA / "raw" / "adni"
SPLIT = DATA / "split" / "split_adni.txt"
PREPROCESSED = DATA / "preprocessed"
ZONES = DATA / "zones"
CARTES = DATA / "cartes"
SCORES = DATA / "scores"
MESURES = DATA / "mesures"
FEATURES = DATA / "features"   # poids et vecteurs des CNN des zones
RUNS = RACINE / "runs"         # modèles entraînés et résultats

# Grille des IRM fournies : 181×217×181, 1 mm, origine (-90, -126, -72) mm (MNI, RAS)
GRILLE_ORIGINE = (181, 217, 181)
AFFINE_ORIGINE = np.array([[1, 0, 0, -90], [0, 1, 0, -126], [0, 0, 1, -72], [0, 0, 0, 1]], float)

# Recadrage : l'union des masques des 817 sujets va de x 15..166, y 13..206, z 0..162 ;
# on garde une marge et des tailles divisibles par 8.
RECADRAGE = (slice(12, 172), slice(10, 210), slice(0, 168))
DECALAGE = np.array([s.start for s in RECADRAGE])
GRILLE = (160, 200, 168)
AFFINE = AFFINE_ORIGINE.copy()
AFFINE[:3, 3] += DECALAGE

# Intensités : z-score dans le cerveau écrêté à ±3,5, puis 1..255 (0 = hors cerveau).
# Un voxel est du LCR si son z-score est < -1,5.
Z_CLIP = 3.5
Q_LCR = round((-1.5 + Z_CLIP) / (2 * Z_CLIP) * 254 + 1)

TACHES = {"CN_AD": ("CN", "AD"), "sMCI_pMCI": ("sMCI", "pMCI")}   # tâches des cartes de différence
# classes de chaque tâche du modèle, dans l'ordre (la dernière est la plus malade)
CLASSES = {"CN_AD": ["CN", "AD"], "sMCI_pMCI": ["sMCI", "pMCI"], "ordinal": ["CN", "sMCI", "pMCI", "AD"]}
PLIS = ["0", "1", "2", "3", "4", "tous"]   # « tous » = train + val, pour les cartes et les scores
PLIS_CV = PLIS[:5]                         # les 5 plis de la validation croisée
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # choisir le GPU : CUDA_VISIBLE_DEVICES


def charger_sujets():
    """Table des 817 sujets : labels, âge, sexe, split, pli et position dans volumes.npy."""
    return pd.read_csv(PREPROCESSED / "sujets.csv")


def config_run(nom):
    """Options d'entraînement d'un run (runs/<nom>/config.json)."""
    return SimpleNamespace(**json.loads((RUNS / nom / "config.json").read_text()))
