"""Chemins et constantes partagés par tout le projet."""
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parent
DATA = RACINE / "data"
RAW = DATA / "raw" / "adni"
SPLIT = DATA / "split" / "split_adni.txt"
PREPROCESSED = DATA / "preprocessed"
ZONES = DATA / "zones"
CARTES = DATA / "cartes"
SCORES = DATA / "scores"
MESURES = DATA / "mesures"
FEATURES = DATA / "features"   # vecteurs et poids des CNN des zones
RUNS = RACINE / "runs"         # modèles entraînés et résultats

# Grille d'origine des IRM fournies : 181×217×181, 1 mm, origine (-90, -126, -72) mm (MNI, RAS)
GRILLE_ORIGINE = (181, 217, 181)
AFFINE_ORIGINE = np.array([[1, 0, 0, -90], [0, 1, 0, -126], [0, 0, 1, -72], [0, 0, 0, 1]], float)

# Recadrage : l'union des masques des 817 sujets va de x 15..166, y 13..206, z 0..162.
# On garde une marge et des tailles divisibles par 8.
RECADRAGE = (slice(12, 172), slice(10, 210), slice(0, 168))
DECALAGE = np.array([s.start for s in RECADRAGE])
GRILLE = tuple(s.stop - s.start for s in RECADRAGE)  # (160, 200, 168)
AFFINE = AFFINE_ORIGINE.copy()
AFFINE[:3, 3] += DECALAGE

# Quantification des intensités : z-score dans le cerveau, écrêté à ±Z_CLIP, puis 1..255
# (0 = hors cerveau). Voxel « LCR » : z-score < Z_LCR.
Z_CLIP = 3.5
Z_LCR = -1.5

TACHES = {"CN_AD": ("CN", "AD"), "sMCI_pMCI": ("sMCI", "pMCI")}   # tâches des cartes de différence
# classes de chaque tâche du modèle, dans l'ordre (la dernière est la plus malade)
CLASSES = {"CN_AD": ["CN", "AD"], "sMCI_pMCI": ["sMCI", "pMCI"], "ordinal": ["CN", "sMCI", "pMCI", "AD"]}
N_PLIS = 5


def q_depuis_z(z):
    """Valeur quantifiée (1..255) correspondant à un z-score."""
    return int(round((z + Z_CLIP) / (2 * Z_CLIP) * 254 + 1))


def charger_sujets():
    """Table des 817 sujets : labels, âge, sexe, split, pli et position dans volumes.npy."""
    return pd.read_csv(PREPROCESSED / "sujets.csv")


def plis():
    """Les 5 plis, plus « tous » (train + val, pour le modèle final)."""
    return [str(k) for k in range(N_PLIS)] + ["tous"]
