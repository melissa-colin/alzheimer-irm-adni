"""Chemins et constantes partagés par toutes les étapes du prétraitement."""
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
DATA = RACINE / "data"
RAW = DATA / "raw" / "adni"
SPLIT = DATA / "split" / "split_adni.txt"
PREPROCESSED = DATA / "preprocessed"
ZONES = DATA / "zones"
CARTES = DATA / "cartes"
SCORES = DATA / "scores"
MESURES = DATA / "mesures"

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

TACHES = {"CN_AD": ("CN", "AD"), "sMCI_pMCI": ("sMCI", "pMCI")}
N_PLIS = 5


def q_depuis_z(z):
    """Valeur quantifiée (1..255) correspondant à un z-score."""
    return int(round((z + Z_CLIP) / (2 * Z_CLIP) * 254 + 1))


def charger_sujets():
    """Table des 817 sujets : labels, âge, sexe, split, pli et position dans volumes.npy."""
    return pd.read_csv(PREPROCESSED / "sujets.csv")


def sujets_train(sujets, tache, pli):
    """Indices (dans volumes.npy) des sujets d'entraînement d'une tâche pour un pli.

    pli = k (0..4) : train = plis différents de k, hors test.
    pli = "tous" : train + val (tout sauf le test), pour le modèle final.
    """
    groupes = TACHES[tache]
    s = sujets[sujets["groupe"].isin(groupes) & (sujets["split"] != "test")]
    if pli != "tous":
        s = s[s["pli"].astype(str) != str(pli)]
    return s


def plis():
    return [str(k) for k in range(N_PLIS)] + ["tous"]
