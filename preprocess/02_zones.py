"""Étape 2 : toutes les zones candidates de l'atlas Harvard-Oxford, avec une valeur de 0 à 1 par voxel.

Atlas : Harvard-Oxford (FSL), le même que HOA06 sur scalablebrainatlas.incf.org, dans sa
version probabiliste. Pour chaque région :
- la valeur d'un voxel est la probabilité (0..1) qu'il appartienne à la région ;
- on ne garde que les voxels de probabilité >= SEUIL, dans la plus grande composante
  connexe (retire les îlots isolés) ;
- l'atlas cortical ne sépare pas les hémisphères : on coupe par le signe de x (x < 0 = G) ;
- ventricules latéraux : l'atlas vient d'adultes jeunes, nos sujets ont 75 ans en moyenne.
  On ajoute les voxels voisins (12 mm max) qui sont du LCR chez une partie des 817 sujets,
  avec pour valeur cette fréquence. Aucun label n'est utilisé : pas de fuite.
On écarte « Cerebral White Matter » et « Cerebral Cortex », qui couvrent tout l'hémisphère.

Sorties dans data/zones/ :
- zones.npz : chaque zone dans sa boîte englobante (grille recadrée 160×200×168), uint8 0..100 ;
- zones.csv : le catalogue (nom, étiquette, côté, taille, boîte dans la grille d'origine, centre) ;
- zones_atlas.nii.gz : les zones en 4D dans la grille d'origine 181×217×181 (pour ITK-SNAP) ;
- zones_etiquettes.nii.gz : une étiquette par voxel (zone la plus probable), pour l'affichage ;
- controle_zones.png : les zones superposées au cerveau moyen.

    python preprocess/02_zones.py
"""
import re

import matplotlib
import nibabel as nib
import numpy as np
import pandas as pd
from nilearn import datasets, image
from scipy.ndimage import binary_dilation, label

import config as C

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEUIL = 0.05           # probabilité minimale d'appartenance
FREQ_LCR = 0.3         # ventricules : fraction de sujets où le voxel voisin est du LCR
VOISINAGE_VENTRICULES = 12
EXCLUES = {"Left Cerebral White Matter", "Right Cerebral White Matter",
           "Left Cerebral Cortex", "Right Cerebral Cortex"}


def slug(texte):
    t = texte.lower().replace("left ", "").replace("right ", "")
    return re.sub(r"[^a-z0-9]+", "_", t).strip("_")


def carte_proba(img4d, i):
    img = image.resample_img(image.index_img(img4d, i), target_affine=C.AFFINE, target_shape=C.GRILLE,
                             interpolation="linear", force_resample=True, copy_header=True)
    return np.clip(np.asarray(img.get_fdata(), dtype=np.float32) / 100, 0, 1)


def plus_grande_composante(support):
    lab, n = label(support)
    if n <= 1:
        return support
    return lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)


def frequence_lcr(volumes):
    q_lcr = C.q_depuis_z(C.Z_LCR)
    freq = np.zeros(C.GRILLE, np.float32)
    for i in range(0, len(volumes), 32):
        v = np.asarray(volumes[i:i + 32])
        freq += ((v > 0) & (v < q_lcr)).sum(0)
    return freq / len(volumes)


def construire_zones(volumes):
    x_mm = np.arange(C.GRILLE[0]) + C.AFFINE[0, 3]
    gauche = (x_mm < 0)[:, None, None]
    freq = None
    zones = []
    for atlas in ["sub", "cort"]:
        a = datasets.fetch_atlas_harvard_oxford(f"{atlas}-prob-1mm")
        img4d = image.load_img(a.maps)
        etiquettes = [l for l in a.labels if l != "Background"]
        for i, etiquette in enumerate(etiquettes):
            if etiquette in EXCLUES:
                continue
            p = carte_proba(img4d, i)
            if atlas == "sub":
                cote = "G" if etiquette.startswith("Left") else "D" if etiquette.startswith("Right") else "G+D"
                variantes = [(cote, p)]
            else:
                variantes = [("G", p * gauche), ("D", p * ~gauche)]
            for cote, pc in variantes:
                if "Lateral Ventricle" in etiquette:
                    freq = frequence_lcr(volumes) if freq is None else freq
                    proche = binary_dilation(pc >= SEUIL, iterations=VOISINAGE_VENTRICULES)
                    proche &= gauche if cote == "G" else ~gauche
                    pc = np.maximum(pc, np.where(proche & (freq >= FREQ_LCR), freq, 0))
                support = plus_grande_composante(pc >= SEUIL)
                if support.sum() < 50:
                    continue
                pc = np.where(support, pc, 0)
                nom = slug(etiquette) + ("" if cote == "G+D" else f"_{cote}")
                zones.append({"nom": nom, "etiquette_ho": etiquette,
                              "atlas": "sous-cortical" if atlas == "sub" else "cortical",
                              "cote": cote, "carte": pc})
                print(f"{nom:55s} {int(support.sum()):7d} voxels", flush=True)
    return zones


def sauvegarder(zones, volumes):
    C.ZONES.mkdir(parents=True, exist_ok=True)
    npz, lignes = {"noms": np.array([z["nom"] for z in zones])}, []
    pile = np.zeros((*C.GRILLE_ORIGINE, len(zones)), np.uint8)
    etiquettes = np.zeros(C.GRILLE_ORIGINE, np.int16)
    meilleure = np.zeros(C.GRILLE_ORIGINE, np.float32)
    sl = tuple(slice(o, o + g) for o, g in zip(C.DECALAGE, C.GRILLE))
    for k, z in enumerate(zones):
        carte = z["carte"]
        idx = np.argwhere(carte > 0)
        lo, hi = idx.min(0), idx.max(0) + 1
        npz[f"debut_{k}"] = lo
        npz[f"zone_{k}"] = np.round(carte[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] * 100).astype(np.uint8)
        pleine = np.zeros(C.GRILLE_ORIGINE, np.float32)
        pleine[sl] = carte
        pile[..., k] = np.round(pleine * 100).astype(np.uint8)
        mieux = pleine > meilleure
        etiquettes[mieux], meilleure[mieux] = k + 1, pleine[mieux]
        lo_o, hi_o = lo + C.DECALAGE, hi + C.DECALAGE
        poids = carte[carte > 0]
        centre = (idx * poids[:, None]).sum(0) / poids.sum() + C.DECALAGE
        lignes.append({"id": k, "nom": z["nom"], "etiquette_ho": z["etiquette_ho"], "atlas": z["atlas"],
                       "cote": z["cote"], "voxels": int(len(idx)), "volume_pondere": round(float(poids.sum()), 1),
                       "boite_origine": f"[{lo_o[0]}:{hi_o[0]}, {lo_o[1]}:{hi_o[1]}, {lo_o[2]}:{hi_o[2]}]",
                       "centre_mm": tuple(np.round((C.AFFINE_ORIGINE @ np.r_[centre, 1])[:3], 1))})
    np.savez_compressed(C.ZONES / "zones.npz", **npz)
    pd.DataFrame(lignes).to_csv(C.ZONES / "zones.csv", index=False)
    nib.save(nib.Nifti1Image(pile, C.AFFINE_ORIGINE), C.ZONES / "zones_atlas.nii.gz")
    nib.save(nib.Nifti1Image(etiquettes, C.AFFINE_ORIGINE), C.ZONES / "zones_etiquettes.nii.gz")
    figure_controle(etiquettes[sl], volumes, len(zones))


def figure_controle(etiquettes, volumes, n):
    moyen = np.asarray(volumes[::10]).astype(np.float32).mean(0)
    coupes = [(1, 94), (1, 110), (1, 70), (2, 48), (2, 95), (0, 55), (0, 79)]
    rng = np.random.default_rng(0)
    couleurs = np.vstack([[0, 0, 0, 0], np.c_[rng.uniform(0.15, 0.95, (n, 3)), np.full(n, 0.55)]])
    fig, axes = plt.subplots(1, len(coupes), figsize=(3 * len(coupes), 3.4), facecolor="#fcfcfb")
    for ax, (axe, i) in zip(axes, coupes):
        ax.imshow(np.rot90(np.take(moyen, i, axis=axe)), cmap="gray")
        ax.imshow(couleurs[np.rot90(np.take(etiquettes, i, axis=axe))], interpolation="nearest")
        ax.set_title(f"{['sagittale x', 'coronale y', 'axiale z'][axe]}={i}", fontsize=9)
        ax.axis("off")
    fig.suptitle(f"{n} zones Harvard-Oxford (zone la plus probable par voxel) sur le cerveau moyen", fontsize=10)
    fig.tight_layout()
    fig.savefig(C.ZONES / "controle_zones.png", dpi=110, facecolor="#fcfcfb")


def main():
    volumes = np.load(C.PREPROCESSED / "volumes.npy", mmap_mode="r")
    zones = construire_zones(volumes)
    sauvegarder(zones, volumes)
    print(f"{len(zones)} zones écrites dans", C.ZONES)


if __name__ == "__main__":
    main()
