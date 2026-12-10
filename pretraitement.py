"""Prétraitement : IRM -> volumes, zones de l'atlas Harvard-Oxford, scores des zones.

    python pretraitement.py

1. volumes : crâne retiré, recadrage, z-score -> data/preprocessed/volumes.npy et sujets.csv
2. zones : atlas probabiliste (voxels >= 5 %), ventricules agrandis au liquide voisin -> data/zones/
3. scores : |d| de Cohen moyen dans chaque zone, entre classes, corrigé de l'âge, calculé sur l'entraînement
   de chaque fold, plus un score « littérature » -> data/scores/zones_scores.csv
"""
import re
from concurrent.futures import ThreadPoolExecutor

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn import datasets, image
from scipy.ndimage import binary_dilation, gaussian_filter, label

import config as C
from donnees import boite, charger_zones, preparer_irm

# 1 = région citée par au moins deux articles d'explicabilité sur ADNI, 0,5 = par un seul
LITTERATURE = {"Hippocampus": 1, "Amygdala": 1, "Parahippocampal Gyrus": 1, "Inferior Temporal Gyrus": 1,
               "Temporal Fusiform Cortex": 1, "Temporal Occipital Fusiform Cortex": 1, "Thalamus": 1,
               "Heschl's Gyrus": 1, "Lateral Ventricle": 0.5, "Middle Temporal Gyrus": 0.5, "Temporal Pole": 0.5,
               "Insular Cortex": 0.5, "Planum Temporale": 0.5}


def volumes():
    colonnes = ["sujet", "id_court", "age", "sexe", "groupe_adni", "conversion", "MMSE", "RAVLT", "FAQ", "ADAS11",
                "copie"]
    csv = pd.read_csv(C.RAW / "list_standardized_tongtong_2017.csv", header=None, names=colonnes)
    split = pd.read_csv(C.SPLIT, sep="\t", comment="#")
    df = csv.drop(columns="copie").merge(split[["sujet", "groupe", "split", "pli"]], on="sujet")
    df["fichier"] = [f"n_mmni_fADNI_{s}_1.5T_t1w.nii.gz" for s in df["sujet"]]
    df.insert(0, "index", np.arange(len(df)))
    C.PREPROCESSED.mkdir(parents=True, exist_ok=True)
    vols = np.lib.format.open_memmap(C.PREPROCESSED / "volumes.npy", mode="w+", dtype=np.uint8,
                                     shape=(len(df), *C.GRILLE))

    def job(i):
        vols[i] = preparer_irm(C.RAW / df["fichier"][i], C.RAW / f"mask_{df['fichier'][i]}")

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(job, range(len(df))))
    vols.flush()
    df.to_csv(C.PREPROCESSED / "sujets.csv", index=False)


def zones(vols):
    gauche = (np.arange(C.GRILLE[0]) + C.AFFINE[0, 3] < 0)[:, None, None]
    liquide = sum(((np.asarray(vols[i:i + 32]) > 0) & (np.asarray(vols[i:i + 32]) < C.Q_LCR)).sum(0)
                  for i in range(0, len(vols), 32)) / len(vols)
    liste = []
    for atlas in ["sub", "cort"]:
        a = datasets.fetch_atlas_harvard_oxford(f"{atlas}-prob-1mm")
        img4d = image.load_img(a.maps)
        for i, etiquette in enumerate(l for l in a.labels if l != "Background"):
            if etiquette.endswith("Cerebral White Matter") or etiquette.endswith("Cerebral Cortex"):
                continue
            p = image.resample_img(image.index_img(img4d, i), target_affine=C.AFFINE, target_shape=C.GRILLE,
                                   interpolation="linear", force_resample=True, copy_header=True)
            p = np.clip(np.asarray(p.get_fdata(), np.float32) / 100, 0, 1)
            if atlas == "sub":
                cote = "G" if etiquette.startswith("Left") else "D" if etiquette.startswith("Right") else ""
                variantes = [(cote, p)]
            else:
                variantes = [("G", p * gauche), ("D", p * ~gauche)]
            for cote, pc in variantes:
                if "Lateral Ventricle" in etiquette:   # l'atlas vient d'adultes jeunes, nos sujets ont 75 ans
                    proche = binary_dilation(pc >= 0.05, iterations=12) & (gauche if cote == "G" else ~gauche)
                    pc = np.maximum(pc, np.where(proche & (liquide >= 0.3), liquide, 0))
                lab, n = label(pc >= 0.05)
                support = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1 if n > 1 else pc >= 0.05
                if support.sum() < 50:
                    continue
                nom = re.sub(r"[^a-z0-9]+", "_", etiquette.lower().replace("left ", "").replace("right ", "")).strip("_")
                liste.append((nom + (f"_{cote}" if cote else ""), etiquette, np.where(support, pc, 0)))

    C.ZONES.mkdir(parents=True, exist_ok=True)
    npz, lignes = {"noms": np.array([n for n, _, _ in liste])}, []
    etiquettes, meilleure = np.zeros(C.GRILLE_ORIGINE, np.int16), np.zeros(C.GRILLE_ORIGINE, np.float32)
    sl = tuple(slice(o, o + g) for o, g in zip(C.DECALAGE, C.GRILLE))
    for k, (nom, etiquette, carte) in enumerate(liste):
        idx = np.argwhere(carte > 0)
        lo, hi = idx.min(0), idx.max(0) + 1
        npz[f"debut_{k}"] = lo
        npz[f"zone_{k}"] = np.round(carte[boite(lo, hi - lo)] * 100).astype(np.uint8)
        pleine = np.zeros(C.GRILLE_ORIGINE, np.float32)
        pleine[sl] = carte
        mieux = pleine > meilleure
        etiquettes[mieux], meilleure[mieux] = k + 1, pleine[mieux]
        poids = carte[carte > 0]
        centre = (idx * poids[:, None]).sum(0) / poids.sum() + C.DECALAGE
        lignes.append({"nom": nom, "etiquette_ho": etiquette, "voxels": len(idx),
                       "centre_mm": tuple(np.round((C.AFFINE_ORIGINE @ np.r_[centre, 1])[:3], 1).tolist())})
    np.savez_compressed(C.ZONES / "zones.npz", **npz)
    pd.DataFrame(lignes).to_csv(C.ZONES / "zones.csv", index=False)
    nib.save(nib.Nifti1Image(etiquettes, C.AFFINE_ORIGINE), C.ZONES / "zones_etiquettes.nii.gz")
    print(len(liste), "zones")


def d_corrige_age(xa, age_a, xb, age_b):
    """d de Cohen (A - B) voxel par voxel, après retrait de l'effet de l'âge estimé sur A (une droite par voxel)."""
    ca = age_a - age_a.mean()
    pente = np.tensordot(ca, xa - xa.mean(0), 1) / (ca ** 2).sum()
    ra = xa - pente * ca[:, None, None, None]
    rb = xb - pente * (age_b - age_a.mean())[:, None, None, None]
    na, nb = len(xa), len(xb)
    ecart = np.sqrt(((na - 1) * ra.var(0, ddof=1) + (nb - 1) * rb.var(0, ddof=1)) / (na + nb - 2))
    return (ra.mean(0) - rb.mean(0)) / (ecart + 1e-3)


def scores(vols):
    sujets = C.charger_sujets()
    cerveau = sum((np.asarray(vols[i:i + 64]) > 0).sum(0) for i in range(0, len(vols), 64)) / len(vols) >= 0.5
    hors_test = sujets[(sujets["split"] != "test") & sujets["groupe"].isin(["CN", "AD", "sMCI", "pMCI"])]
    idx = hors_test["index"].to_numpy()
    lisses = np.empty((len(idx), *C.GRILLE), np.float32)

    def job(j):
        lisses[j] = gaussian_filter(np.asarray(vols[idx[j]], np.float32) / 255, 2.0)

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(job, range(len(idx))))
    position = {v: j for j, v in enumerate(idx)}
    catalogue, liste = pd.read_csv(C.ZONES / "zones.csv"), charger_zones()[1]
    out = catalogue[["nom", "voxels"]].copy()
    out["litterature"] = [next((s for debut, s in LITTERATURE.items()
                                if e.replace("Left ", "").replace("Right ", "").startswith(debut)), 0)
                          for e in catalogue["etiquette_ho"]]
    for tache, (gA, gB) in C.TACHES.items():
        for pli in C.PLIS + ["tous"]:   # « tous » : entraînement + validation, pour le d moyen
            train = hors_test[hors_test["pli"].astype(str) != pli]
            A, B = train[train["groupe"] == gA], train[train["groupe"] == gB]
            d = d_corrige_age(lisses[[position[v] for v in A["index"]]], A["age"].to_numpy(np.float32),
                              lisses[[position[v] for v in B["index"]]], B["age"].to_numpy(np.float32)) * cerveau
            d = d.astype(np.float16).astype(np.float32)
            dans = [(d[boite(debut, w.shape)], w) for debut, w in liste]
            brut = np.array([(np.abs(b) * w).sum() / w.sum() for b, w in dans])
            out[f"score_{tache}_pli{pli}"] = np.round(brut / brut.max(), 4)
            if pli == "tous":
                out[f"d_moyen_{tache}"] = np.round([(b * w).sum() / w.sum() for b, w in dans], 4)
            print(tache, pli, flush=True)
    C.SCORES.mkdir(parents=True, exist_ok=True)
    out.to_csv(C.SCORES / "zones_scores.csv", index=False)


if __name__ == "__main__":
    volumes()
    vols = np.load(C.PREPROCESSED / "volumes.npy", mmap_mode="r")
    zones(vols)
    scores(vols)
