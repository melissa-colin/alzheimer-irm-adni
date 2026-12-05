"""Volumes : IRM brutes -> data/preprocessed/volumes.npy (817 × 160 × 200 × 168, uint8) et sujets.csv."""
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
    # les colonnes 10 et 11 du CSV fourni sont identiques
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
