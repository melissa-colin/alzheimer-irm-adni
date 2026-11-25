"""Mesures : des mesures propres à chaque sujet et à chaque zone.

Le score de pertinence est le même pour tous les patients. Pour choisir les zones selon
le patient, on mesure dans chaque zone (moyennes pondérées par la probabilité de l'atlas) :
- intensite : intensité moyenne des voxels du cerveau (0..1) ;
- lcr : part du LCR (voxels sombres, z-score < -1,5), signe d'atrophie ;
- cerveau : part de la zone qui est dans le cerveau (baisse si le cortex s'amincit).
Aucun label n'est utilisé : pas de fuite, on peut le calculer pour tous les sujets.

Sortie : data/mesures/mesures_zones.csv, une ligne par sujet (même ordre que sujets.csv),
colonnes <mesure>__<nom de zone>.

    python -m preprocess mesures
"""
import numpy as np

import config as C
from donnees import mesures_zones


def main(args=None):
    sujets = C.charger_sujets()
    volumes = np.load(C.PREPROCESSED / "volumes.npy")   # 4,4 Go en mémoire
    mesures = mesures_zones(volumes)
    mesures.insert(0, "sujet", sujets["sujet"])
    mesures.insert(0, "index", sujets["index"])
    C.MESURES.mkdir(parents=True, exist_ok=True)
    mesures.to_csv(C.MESURES / "mesures_zones.csv", index=False)
    print(f"{len(sujets)} sujets × {mesures.shape[1] - 2} mesures écrits dans", C.MESURES)
