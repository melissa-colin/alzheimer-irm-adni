"""Mesures par sujet et par zone (intensité, part de LCR, part dans le cerveau) -> data/mesures/."""
import numpy as np

import config as C
from donnees import mesures_zones


def main():
    sujets = C.charger_sujets()
    volumes = np.load(C.PREPROCESSED / "volumes.npy")
    mesures = mesures_zones(volumes)
    mesures.insert(0, "sujet", sujets["sujet"])
    mesures.insert(0, "index", sujets["index"])
    C.MESURES.mkdir(parents=True, exist_ok=True)
    mesures.to_csv(C.MESURES / "mesures_zones.csv", index=False)
    print(f"{len(sujets)} sujets × {mesures.shape[1] - 2} mesures écrits dans", C.MESURES)
