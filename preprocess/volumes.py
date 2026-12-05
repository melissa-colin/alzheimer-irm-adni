"""Volumes : des IRM brutes à un tableau compact, prêt pour l'entraînement.

Pour chaque sujet : IRM T1 × masque du cerveau (retire le crâne), recadrage fixe
autour du cerveau, z-score dans le cerveau, écrêtage à ±3,5 puis 8 bits
(0 = hors cerveau, 1..255 = intensités).

Sorties dans data/preprocessed/ :
- volumes.npy : 817 × 160 × 200 × 168, uint8 (≈ 4,4 Go), lisible en memmap ;
- sujets.csv : une ligne par sujet, dans l'ordre de volumes.npy, avec labels,
  âge, sexe, split et pli (de data/split/split_adni.txt).

    python -m preprocess volumes
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import config as C
from donnees import preparer_irm

COLONNES_CSV = ["sujet", "id_court", "age", "sexe", "groupe_adni", "conversion",
                "MMSE", "RAVLT", "FAQ", "ADAS11", "ADAS11_copie"]


def table_sujets():
    csv = pd.read_csv(C.RAW / "list_standardized_tongtong_2017.csv", header=None, names=COLONNES_CSV)
    split = pd.read_csv(C.SPLIT, sep="\t", comment="#")
    df = csv.merge(split[["sujet", "groupe", "split", "pli"]], on="sujet")
    df["fichier"] = [f"n_mmni_fADNI_{s}_1.5T_t1w.nii.gz" for s in df["sujet"]]
    df.insert(0, "index", np.arange(len(df)))
    # Les colonnes 10 et 11 du CSV fourni sont identiques (ADAS-11) : on garde une seule copie.
    return df.drop(columns=["ADAS11_copie"])


def main():
    df = table_sujets()
    C.PREPROCESSED.mkdir(parents=True, exist_ok=True)
    volumes = np.lib.format.open_memmap(C.PREPROCESSED / "volumes.npy", mode="w+", dtype=np.uint8,
                                        shape=(len(df), *C.GRILLE))

    def job(i):
        volumes[i] = preparer_irm(C.RAW / df["fichier"][i], C.RAW / f"mask_{df['fichier'][i]}")

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(job, range(len(df))))
    volumes.flush()
    df.to_csv(C.PREPROCESSED / "sujets.csv", index=False)
