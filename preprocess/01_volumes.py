"""Étape 1 : des IRM brutes à un tableau compact, prêt pour l'entraînement.

Pour chaque sujet : IRM T1 × masque du cerveau (retire le crâne), recadrage fixe
autour du cerveau, z-score dans le cerveau, écrêtage à ±3,5 puis 8 bits
(0 = hors cerveau, 1..255 = intensités).

Sorties dans data/preprocessed/ :
- volumes.npy : 817 × 160 × 200 × 168, uint8 (≈ 4,4 Go), lisible en memmap ;
- sujets.csv : une ligne par sujet, dans l'ordre de volumes.npy, avec labels,
  âge, sexe, split et pli (de data/split/split_adni.txt).

    python preprocess/01_volumes.py [--limite 20]
"""
import argparse
from concurrent.futures import ThreadPoolExecutor

import nibabel as nib
import numpy as np
import pandas as pd

import config as C

COLONNES_CSV = ["sujet", "id_court", "age", "sexe", "groupe_adni", "conversion",
                "MMSE", "RAVLT", "FAQ", "ADAS11", "ADAS11_copie"]


def table_sujets():
    csv = pd.read_csv(C.RAW / "list_standardized_tongtong_2017.csv", header=None, names=COLONNES_CSV)
    split = pd.read_csv(C.SPLIT, sep="\t", comment="#")
    df = csv.merge(split[["sujet", "groupe", "split", "pli"]], on="sujet", how="left", validate="1:1")
    if df["split"].isna().any():
        raise ValueError("des sujets du CSV sont absents de split_adni.txt")
    df["fichier"] = [f"n_mmni_fADNI_{s}_1.5T_t1w.nii.gz" for s in df["sujet"]]
    df.insert(0, "index", np.arange(len(df)))
    # Les colonnes 10 et 11 du CSV fourni sont identiques (ADAS-11) : on garde une seule copie.
    return df.drop(columns=["ADAS11_copie"])


def traiter(sujet):
    t1 = nib.load(C.RAW / f"n_mmni_fADNI_{sujet}_1.5T_t1w.nii.gz").get_fdata(dtype=np.float32)
    masque = nib.load(C.RAW / f"mask_n_mmni_fADNI_{sujet}_1.5T_t1w.nii.gz").get_fdata(dtype=np.float32) > 0
    n_cerveau = int(masque.sum())
    t1, masque = t1[C.RECADRAGE], masque[C.RECADRAGE]
    if int(masque.sum()) != n_cerveau:
        raise ValueError(f"{sujet} : le recadrage coupe le cerveau")
    cerveau = t1[masque]
    z = (t1 - cerveau.mean()) / (cerveau.std() + 1e-6)
    q = np.round((np.clip(z, -C.Z_CLIP, C.Z_CLIP) + C.Z_CLIP) / (2 * C.Z_CLIP) * 254) + 1
    return np.where(masque, q, 0).astype(np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limite", type=int, default=None, help="ne traiter que N sujets (test)")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    df = table_sujets()
    if args.limite:
        df = df.head(args.limite).copy()
    C.PREPROCESSED.mkdir(parents=True, exist_ok=True)
    volumes = np.lib.format.open_memmap(C.PREPROCESSED / "volumes.npy", mode="w+", dtype=np.uint8,
                                        shape=(len(df), *C.GRILLE))

    def job(i):
        volumes[i] = traiter(df["sujet"].iloc[i])

    with ThreadPoolExecutor(args.workers) as pool:
        for k, _ in enumerate(pool.map(job, range(len(df))), 1):
            if k % 100 == 0 or k == len(df):
                print(f"{k}/{len(df)}", flush=True)
    volumes.flush()
    df.to_csv(C.PREPROCESSED / "sujets.csv", index=False)
    print("écrit", C.PREPROCESSED / "volumes.npy", volumes.shape)


if __name__ == "__main__":
    main()
