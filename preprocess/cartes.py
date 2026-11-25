"""Cartes : cartes de différence entre classes, voxel par voxel, sur le train seul.

Pour chaque tâche (CN/AD, sMCI/pMCI) et chaque pli (0..4, et « tous » = train + val pour
le modèle final), on calcule le d de Cohen entre les deux classes, après correction de
l'âge :
- les IRM sont lissées (gaussienne σ = 2 voxels, ≈ 4,7 mm de largeur à mi-hauteur) ;
- l'effet de l'âge est estimé voxel par voxel par régression linéaire sur la première
  classe (CN ou sMCI) du train, puis retiré des deux classes ;
- d > 0 : intensité plus forte dans la première classe, donc moins de LCR / plus de tissu
  que dans la seconde (signe attendu d'atrophie chez AD ou pMCI).
Le test n'est jamais utilisé.

Sorties dans data/cartes/ :
- d_<tache>_pli<k>.npy : carte du d de Cohen signé (float16, grille 160×200×168) ;
- cartes_difference.png : les cartes « tous » des deux tâches.

    python -m preprocess cartes
"""
from concurrent.futures import ThreadPoolExecutor

import matplotlib
import numpy as np
from scipy.ndimage import gaussian_filter

import config as C

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SIGMA = 2.0


def lisser_tout(volumes, indices):
    """IRM lissées, intensités ramenées dans [0, 1] (float32), pour les sujets demandés."""
    out = np.empty((len(indices), *C.GRILLE), np.float32)

    def job(j):
        out[j] = gaussian_filter(np.asarray(volumes[indices[j]], np.float32) / 255, SIGMA)

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(job, range(len(indices))))
    return out


def d_corrige_age(xa, age_a, xb, age_b):
    """d de Cohen (A - B) voxel par voxel, après retrait de l'effet de l'âge estimé par
    régression linéaire sur le groupe A (une pente par voxel)."""
    ca = age_a - age_a.mean()
    pente = np.tensordot(ca, xa - xa.mean(0), 1) / (ca ** 2).sum()
    ra = xa - pente * ca[:, None, None, None]
    rb = xb - pente * (age_b - age_a.mean())[:, None, None, None]
    na, nb = len(xa), len(xb)
    ecart = np.sqrt(((na - 1) * ra.var(0, ddof=1) + (nb - 1) * rb.var(0, ddof=1)) / (na + nb - 2))
    return ((ra.mean(0) - rb.mean(0)) / (ecart + 1e-3)).astype(np.float32)


def main(args=None):
    C.CARTES.mkdir(parents=True, exist_ok=True)
    sujets = C.charger_sujets()
    volumes = np.load(C.PREPROCESSED / "volumes.npy", mmap_mode="r")
    cerveau = np.zeros(C.GRILLE, np.float32)
    for i in range(0, len(volumes), 64):
        cerveau += (np.asarray(volumes[i:i + 64]) > 0).sum(0)
    cerveau = cerveau / len(volumes) >= 0.5

    hors_test = sujets[(sujets["split"] != "test") & sujets["groupe"].isin(["CN", "AD", "sMCI", "pMCI"])]
    print(f"lissage de {len(hors_test)} IRM (le test n'est pas chargé)", flush=True)
    idx = hors_test["index"].to_numpy()
    lisses = lisser_tout(volumes, idx)
    position = {v: j for j, v in enumerate(idx)}

    cartes_tous = {}
    for tache, (gA, gB) in C.TACHES.items():
        for pli in C.plis():
            train = hors_test[hors_test["pli"].astype(str) != pli]
            A, B = train[train["groupe"] == gA], train[train["groupe"] == gB]
            d = d_corrige_age(lisses[[position[v] for v in A["index"]]], A["age"].to_numpy(np.float32),
                              lisses[[position[v] for v in B["index"]]], B["age"].to_numpy(np.float32)) * cerveau
            np.save(C.CARTES / f"d_{tache}_pli{pli}.npy", d.astype(np.float16))
            print(f"{tache} pli {pli} : {len(A)} {gA} / {len(B)} {gB}, |d| max {np.abs(d).max():.2f}", flush=True)
            if pli == "tous":
                cartes_tous[tache] = d
    figure(cartes_tous, volumes)


def figure(cartes, volumes):
    moyen = np.asarray(volumes[::10]).astype(np.float32).mean(0)
    coupes = [(1, 94), (2, 50), (0, 55), (2, 95)]
    fig, axes = plt.subplots(len(cartes), len(coupes), figsize=(3.2 * len(coupes), 3.4 * len(cartes)),
                             facecolor="#fcfcfb", squeeze=False)
    for r, (tache, d) in enumerate(cartes.items()):
        lim = np.percentile(np.abs(d[d != 0]), 99.5)
        for c, (axe, i) in enumerate(coupes):
            ax = axes[r, c]
            ax.imshow(np.rot90(np.take(moyen, i, axis=axe)), cmap="gray")
            s = np.rot90(np.take(d, i, axis=axe))
            im = ax.imshow(np.ma.masked_where(np.abs(s) < 0.3 * lim, s), cmap="RdBu_r", vmin=-lim, vmax=lim)
            ax.set_title(f"{tache} — {['sagittale x', 'coronale y', 'axiale z'][axe]}={i}", fontsize=8)
            ax.axis("off")
        fig.colorbar(im, ax=axes[r, :], fraction=0.015, label="d de Cohen (rouge : 1re classe > 2e)")
    fig.suptitle("Cartes de différence corrigées de l'âge (train + val, sans le test)", fontsize=10)
    fig.savefig(C.CARTES / "cartes_difference.png", dpi=110, facecolor="#fcfcfb")

