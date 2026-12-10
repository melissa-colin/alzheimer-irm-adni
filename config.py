"""Chemins et réglages du modèle final."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

RACINE = Path(__file__).resolve().parent
DATA = RACINE / "data"
RAW = DATA / "raw" / "adni"
SPLIT = DATA / "split" / "split_adni.txt"
PREPROCESSED = DATA / "preprocessed"
ZONES = DATA / "zones"
SCORES = DATA / "scores"
RUNS = RACINE / "runs"

# IRM fournies : 181×217×181 voxels de 1 mm ; on recadre sur une boîte qui contient tous les cerveaux
GRILLE_ORIGINE = (181, 217, 181)
AFFINE_ORIGINE = np.array([[1, 0, 0, -90], [0, 1, 0, -126], [0, 0, 1, -72], [0, 0, 0, 1]], float)
RECADRAGE = (slice(12, 172), slice(10, 210), slice(0, 168))
DECALAGE = np.array([s.start for s in RECADRAGE])
GRILLE = (160, 200, 168)
AFFINE = AFFINE_ORIGINE.copy()
AFFINE[:3, 3] += DECALAGE

# intensités centrées-réduites dans le cerveau, écrêtées à ±3,5 puis codées de 1 à 255 ; liquide si z < -1,5
Z_CLIP = 3.5
Q_LCR = round((-1.5 + Z_CLIP) / (2 * Z_CLIP) * 254 + 1)

TACHES = {"CN_AD": ("CN", "AD"), "sMCI_pMCI": ("sMCI", "pMCI")}   # cartes de différence
CLASSES = {"CN_AD": ["CN", "AD"], "sMCI_pMCI": ["sMCI", "pMCI"], "ordinal": ["CN", "sMCI", "pMCI", "AD"]}
PLIS = ["0", "1", "2", "3", "4"]
K = {"CN_AD": 16, "ordinal": 24}             # zones gardées par patient
DROPOUT = {"CN_AD": 0.05, "ordinal": 0.3}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def charger_sujets():
    return pd.read_csv(PREPROCESSED / "sujets.csv")


def dossier_run(tache, graine):
    return RUNS / tache / f"graine{graine}"
