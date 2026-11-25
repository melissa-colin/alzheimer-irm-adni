"""Cartes sur le cerveau (nilearn) : coupes centrées sur l'hippocampe gauche."""
from ast import literal_eval

import matplotlib
import nibabel as nib
import numpy as np
import pandas as pd
from nilearn import plotting

import config as C

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CENTRE = literal_eval(pd.read_csv(C.ZONES / "zones.csv").set_index("nom").loc["hippocampus_G", "centre_mm"])


def image(vol):
    """Volume sur la grille recadrée (160×200×168) -> image NIfTI dans l'espace MNI 1 mm."""
    return nib.Nifti1Image(np.asarray(vol, np.float32), C.AFFINE)


def etiquettes_zones():
    """Grille recadrée : numéro de la zone la plus probable en chaque voxel (-1 hors zones)."""
    lab = np.asarray(nib.load(str(C.ZONES / "zones_etiquettes.nii.gz")).dataobj)[C.RECADRAGE]
    return lab.astype(int) - 1   # dans le fichier, 0 = hors zones et la zone i vaut i + 1


def peindre(valeurs, lab):
    """Une valeur par zone -> volume (chaque voxel prend la valeur de sa zone)."""
    return np.where(lab >= 0, np.append(np.asarray(valeurs, np.float32), 0)[lab], 0)


def dessiner(vol, fond, titre, ax=None, signe=False):
    """Carte sur 3 coupes ; échelle au 99e centile des voxels non nuls, rien sous 10 %."""
    nz = np.abs(vol[vol != 0])
    vmax = float(np.percentile(nz, 99)) if nz.size else 1.0
    plotting.plot_stat_map(image(vol), bg_img=image(fond), cut_coords=CENTRE, axes=ax, title=titre,
                           threshold=0.1 * vmax, vmax=vmax, cmap="RdBu_r" if signe else "YlOrRd",
                           symmetric_cbar=signe, black_bg=False, draw_cross=False, annotate=False)


def planche(cartes, fond, chemin=None):
    """Une ligne par carte (titre, volume, signée ?) ; enregistre si chemin, sinon renvoie la figure."""
    fig, axes = plt.subplots(len(cartes), 1, figsize=(11, 3.2 * len(cartes)))
    for ax, (titre, vol, signe) in zip(np.atleast_1d(axes), cartes):
        dessiner(vol, fond, titre, ax, signe)
    if chemin is None:
        return fig
    fig.savefig(chemin, dpi=100)
    plt.close(fig)
