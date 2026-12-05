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
FEATURES = DATA / "features"
RUNS = RACINE / "runs"

# grille des IRM fournies (181×217×181 voxels de 1 mm)
GRILLE_ORIGINE = (181, 217, 181)
AFFINE_ORIGINE = np.array([[1, 0, 0, -90], [0, 1, 0, -126], [0, 0, 1, -72], [0, 0, 0, 1]], float)

# recadrage : contient le cerveau des 817 sujets, tailles divisibles par 8
RECADRAGE = (slice(12, 172), slice(10, 210), slice(0, 168))
DECALAGE = np.array([s.start for s in RECADRAGE])
GRILLE = (160, 200, 168)
AFFINE = AFFINE_ORIGINE.copy()
AFFINE[:3, 3] += DECALAGE

# intensités : z-score écrêté à ±3,5 codé en 1..255 ; liquide du cerveau (LCR) si z < -1,5
Z_CLIP = 3.5
Q_LCR = round((-1.5 + Z_CLIP) / (2 * Z_CLIP) * 254 + 1)

TACHES = {"CN_AD": ("CN", "AD"), "sMCI_pMCI": ("sMCI", "pMCI")}   # pour les cartes de différence
CLASSES = {"CN_AD": ["CN", "AD"], "sMCI_pMCI": ["sMCI", "pMCI"], "ordinal": ["CN", "sMCI", "pMCI", "AD"]}
PLIS = ["0", "1", "2", "3", "4", "tous"]   # « tous » = train + val
PLIS_CV = PLIS[:5]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def charger_sujets():
    return pd.read_csv(PREPROCESSED / "sujets.csv")


def config_run(nom):
    return SimpleNamespace(**json.loads((RUNS / nom / "config.json").read_text()))
