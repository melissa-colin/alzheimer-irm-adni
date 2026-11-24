"""Étape 5 : des mesures propres à chaque sujet et à chaque zone.

Le score de l'étape 4 est le même pour tous les patients. Pour choisir les zones selon
le patient, on mesure dans chaque zone (moyennes pondérées par la probabilité de l'atlas) :
- intensite : intensité moyenne des voxels du cerveau (0..1) ;
- lcr : part du LCR (voxels sombres, z-score < -1,5), signe d'atrophie ;
- cerveau : part de la zone qui est dans le cerveau (baisse si le cortex s'amincit).
Aucun label n'est utilisé : pas de fuite, on peut le calculer pour tous les sujets.

Sortie : data/mesures/mesures_zones.csv, une ligne par sujet (même ordre que sujets.csv),
colonnes <mesure>__<nom de zone>.

    python preprocess/05_mesures_sujets.py
"""
import numpy as np
import pandas as pd

import config as C


def main():
    sujets = C.charger_sujets()
    volumes = np.load(C.PREPROCESSED / "volumes.npy", mmap_mode="r")
    z = np.load(C.ZONES / "zones.npz")
    noms = list(z["noms"])
    q_lcr = C.q_depuis_z(C.Z_LCR)
    colonnes = {"index": sujets["index"], "sujet": sujets["sujet"]}
    volumes = np.asarray(volumes)  # 4,4 Go en mémoire : chaque zone se lit d'un coup pour tous les sujets
    for k, nom in enumerate(noms):
        debut, w = z[f"debut_{k}"], z[f"zone_{k}"].astype(np.float32) / 100
        sl = (slice(None),) + tuple(slice(o, o + s) for o, s in zip(debut, w.shape))
        v = volumes[sl]
        dans = v > 0
        vf = v.astype(np.float32) / 255
        poids_cerveau = (dans * w).sum((1, 2, 3))
        colonnes[f"intensite__{nom}"] = np.round((vf * w).sum((1, 2, 3)) / np.maximum(poids_cerveau, 1e-6), 4)
        colonnes[f"lcr__{nom}"] = np.round(((dans & (v < q_lcr)) * w).sum((1, 2, 3)) / np.maximum(poids_cerveau, 1e-6), 4)
        colonnes[f"cerveau__{nom}"] = np.round(poids_cerveau / w.sum(), 4)
    C.MESURES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(colonnes).to_csv(C.MESURES / "mesures_zones.csv", index=False)
    print(f"{len(sujets)} sujets × {len(noms)} zones × 3 mesures écrits dans", C.MESURES)


if __name__ == "__main__":
    main()
