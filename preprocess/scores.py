"""Scores : pertinence 0..1 de chaque zone (|d| moyen dans la zone, divisé par le maximum),
par tâche et par pli, plus un score « littérature » rempli à la main -> data/scores/."""
import numpy as np
import pandas as pd

import config as C
from donnees import boite, charger_zones

# 1 = région rapportée par au moins deux articles du projet, 0,5 = par un seul
LITTERATURE = {
    "Hippocampus": 1.0,
    "Amygdala": 1.0,
    "Parahippocampal Gyrus": 1.0,
    "Inferior Temporal Gyrus": 1.0,
    "Temporal Fusiform Cortex": 1.0,
    "Temporal Occipital Fusiform Cortex": 1.0,
    "Thalamus": 1.0,
    "Heschl's Gyrus": 1.0,
    "Lateral Ventricle": 0.5,
    "Middle Temporal Gyrus": 0.5,
    "Temporal Pole": 0.5,
    "Insular Cortex": 0.5,
    "Planum Temporale": 0.5,
}


def score_litterature(etiquette):
    for debut, s in LITTERATURE.items():
        if etiquette.replace("Left ", "").replace("Right ", "").startswith(debut):
            return s
    return 0.0


def main():
    catalogue = pd.read_csv(C.ZONES / "zones.csv")
    zones = charger_zones()[1]
    out = catalogue[["id", "nom", "etiquette_ho", "atlas", "cote", "voxels"]].copy()
    out["litterature"] = [score_litterature(e) for e in catalogue["etiquette_ho"]]

    for tache in C.TACHES:
        for pli in C.PLIS:
            d = np.load(C.CARTES / f"d_{tache}_pli{pli}.npy").astype(np.float32)
            brut, signe = [], []
            for debut, w in zones:
                bloc = d[boite(debut, w.shape)]
                brut.append(float((np.abs(bloc) * w).sum() / w.sum()))
                signe.append(float((bloc * w).sum() / w.sum()))
            brut = np.array(brut)
            out[f"score_{tache}_pli{pli}"] = np.round(brut / brut.max(), 4)
            if pli == "tous":
                out[f"d_moyen_{tache}"] = np.round(signe, 4)

    C.SCORES.mkdir(parents=True, exist_ok=True)
    out.to_csv(C.SCORES / "zones_scores.csv", index=False)
    for tache in C.TACHES:
        col = f"score_{tache}_plitous"
        top = out.sort_values(col, ascending=False).head(12)
        print(f"\n{tache} : 12 zones les plus pertinentes (train + val)")
        print(top[["nom", col, f"d_moyen_{tache}", "litterature"]].to_string(index=False))

