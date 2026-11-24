"""Étape 4 : un score de pertinence entre 0 et 1 pour chaque zone.

Pour chaque tâche et chaque pli (sur le train seul, carte de l'étape 3) :
    score brut = moyenne de |d| dans la zone, pondérée par la probabilité de l'atlas
    score      = score brut / score brut de la meilleure zone (donc entre 0 et 1)
On note aussi le signe moyen de d (direction de l'effet) et, sur les plis 0 à 4, la
moyenne et l'écart-type du score : un écart-type élevé veut dire que la zone ne ressort
pas de façon stable.

La colonne « litterature » est remplie à la main à partir des 7 articles d'explicabilité
du projet (Zhu 2021, Nguyen 2021, Liu 2018, Jang 2022, Rieke 2018, Böhle 2019, Wen 2020) :
1 = région rapportée par au moins deux articles, 0,5 = par un seul ou en partie, 0 = jamais.
Elle n'utilise aucune donnée, donc aucune fuite.

Sortie : data/scores/zones_scores.csv (une ligne par zone de data/zones/zones.csv).

    python preprocess/04_scores_zones.py
"""
import numpy as np
import pandas as pd

import config as C

# étiquette Harvard-Oxford (début du nom) -> score littérature
LITTERATURE = {
    "Hippocampus": 1.0,                   # les 6 articles qui rapportent des régions
    "Amygdala": 1.0,                      # DA-MIDL, deep grading, Böhle
    "Parahippocampal Gyrus": 1.0,         # deep grading, Liu, Rieke, Böhle
    "Inferior Temporal Gyrus": 1.0,       # Rieke, Böhle
    "Temporal Fusiform Cortex": 1.0,      # Liu, Rieke (« fusiform »)
    "Temporal Occipital Fusiform Cortex": 1.0,
    "Thalamus": 1.0,                      # DA-MIDL, deep grading
    "Heschl's Gyrus": 1.0,                # gyrus temporal transverse : deep grading, Böhle
    "Lateral Ventricle": 0.5,             # M3T, deep grading (corne temporale seulement)
    "Middle Temporal Gyrus": 0.5,         # Rieke
    "Temporal Pole": 0.5,                 # Böhle (rang moyen)
    "Insular Cortex": 0.5,                # deep grading (insula postérieure)
    "Planum Temporale": 0.5,              # Böhle
}


def score_litterature(etiquette):
    for debut, s in LITTERATURE.items():
        if etiquette.replace("Left ", "").replace("Right ", "").startswith(debut):
            return s
    return 0.0


def charger_zones():
    z = np.load(C.ZONES / "zones.npz")
    noms = list(z["noms"])
    return [(z[f"debut_{k}"], z[f"zone_{k}"].astype(np.float32) / 100) for k in range(len(noms))]


def main():
    catalogue = pd.read_csv(C.ZONES / "zones.csv")
    zones = charger_zones()
    out = catalogue[["id", "nom", "etiquette_ho", "atlas", "cote", "voxels"]].copy()
    out["litterature"] = [score_litterature(e) for e in catalogue["etiquette_ho"]]

    for tache in C.TACHES:
        for pli in C.plis():
            d = np.load(C.CARTES / f"d_{tache}_pli{pli}.npy").astype(np.float32)
            brut, signe = [], []
            for debut, w in zones:
                bloc = d[tuple(slice(o, o + s) for o, s in zip(debut, w.shape))]
                brut.append(float((np.abs(bloc) * w).sum() / w.sum()))
                signe.append(float((bloc * w).sum() / w.sum()))
            brut = np.array(brut)
            out[f"score_{tache}_pli{pli}"] = np.round(brut / brut.max(), 4)
            if pli == "tous":
                out[f"d_moyen_{tache}"] = np.round(signe, 4)
        cols = [f"score_{tache}_pli{k}" for k in range(C.N_PLIS)]
        out[f"score_{tache}_moyenne_plis"] = out[cols].mean(1).round(4)
        out[f"score_{tache}_ecart_plis"] = out[cols].std(1).round(4)

    C.SCORES.mkdir(parents=True, exist_ok=True)
    out.to_csv(C.SCORES / "zones_scores.csv", index=False)
    for tache in C.TACHES:
        col = f"score_{tache}_plitous"
        top = out.sort_values(col, ascending=False).head(12)
        print(f"\n{tache} : 12 zones les plus pertinentes (train + val)")
        print(top[["nom", col, f"score_{tache}_ecart_plis", f"d_moyen_{tache}", "litterature"]].to_string(index=False))


if __name__ == "__main__":
    main()
