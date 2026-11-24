"""Étape 3 : cartes de différence entre classes, voxel par voxel, sur le train seul.

Pour chaque tâche (CN/AD, sMCI/pMCI) et chaque pli (0..4, et « tous » = train + val pour
le modèle final), on calcule le d de Cohen entre les deux classes, après correction de
l'âge :
- les IRM sont lissées (gaussienne σ = 2 voxels, ≈ 4,7 mm de largeur à mi-hauteur) ;
- l'effet de l'âge est estimé voxel par voxel par régression linéaire sur la première
  classe (CN ou sMCI) du train, puis retiré des deux classes ;
- d > 0 : intensité plus forte dans la première classe, donc moins de LCR / plus de tissu
  que dans la seconde (signe attendu d'atrophie chez AD ou pMCI).
Le test n'est jamais utilisé.

On en tire aussi des zones « issues des données » : les amas de voxels où |d| est le plus
fort (1 % des voxels du cerveau), d'au moins 300 voxels, avec |d| normalisé pour valeur.

Sorties dans data/cartes/ :
- d_<tache>_pli<k>.npy : carte du d de Cohen signé (float16, grille 160×200×168) ;
- zones_donnees_<tache>_pli<k>.npz : zones issues des données, même format que zones.npz ;
- cartes_difference.png : les cartes « tous » des deux tâches.

    python preprocess/03_cartes_difference.py
"""
from concurrent.futures import ThreadPoolExecutor

import matplotlib
import numpy as np
from scipy.ndimage import gaussian_filter, label

import config as C

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SIGMA = 2.0
TOP_POURCENT = 1.0
TAILLE_MIN = 300
MAX_ZONES = 20


def lisser_tout(volumes, indices):
    """IRM lissées, intensités ramenées dans [0, 1] (float32), pour les sujets demandés."""
    out = np.empty((len(indices), *C.GRILLE), np.float32)

    def job(j):
        out[j] = gaussian_filter(np.asarray(volumes[indices[j]], np.float32) / 255, SIGMA)

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(job, range(len(indices))))
    return out


def sommes(lisses, pos, ages):
    """Sommes nécessaires au d de Cohen corrigé de l'âge pour un groupe de sujets."""
    x = lisses[pos]
    a = ages[:, None, None, None].astype(np.float64)
    return {"n": len(pos), "sa": a.sum(), "saa": (a ** 2).sum(),
            "sx": x.sum(0, dtype=np.float64), "sxx": (x.astype(np.float64) ** 2).sum(0),
            "sxa": (x * a).sum(0)}


def ajouter(s1, s2):
    return {k: s1[k] + s2[k] for k in s1}


def d_corrige_age(sA, sB):
    """d de Cohen (A - B) après retrait de l'effet de l'âge estimé sur le groupe A."""
    def moments(s):
        n = s["n"]
        mx, ma = s["sx"] / n, s["sa"] / n
        vx = s["sxx"] / n - mx ** 2
        va = s["saa"] / n - ma ** 2
        cxa = s["sxa"] / n - mx * ma
        return n, mx, ma, vx, va, cxa

    nA, mxA, maA, vxA, vaA, cA = moments(sA)
    nB, mxB, maB, vxB, vaB, cB = moments(sB)
    pente = cA / max(vaA, 1e-6)                       # effet de l'âge, voxel par voxel, sur A
    mA, mB = mxA, mxB - pente * (maB - maA)            # moyennes ramenées à l'âge moyen de A
    vA = np.maximum(vxA - 2 * pente * cA + pente ** 2 * vaA, 0) * nA / (nA - 1)
    vB = np.maximum(vxB - 2 * pente * cB + pente ** 2 * vaB, 0) * nB / (nB - 1)
    ecart = np.sqrt(((nA - 1) * vA + (nB - 1) * vB) / (nA + nB - 2))
    return ((mA - mB) / (ecart + 1e-3)).astype(np.float32)


def zones_donnees(d, cerveau):
    absd = np.abs(d) * cerveau
    seuil = np.percentile(absd[cerveau], 100 - TOP_POURCENT)
    lab, n = label(absd >= seuil)
    tailles = np.bincount(lab.ravel())[1:]
    ordre = [i + 1 for i in np.argsort(tailles)[::-1] if tailles[i] >= TAILLE_MIN][:MAX_ZONES]
    norme = np.percentile(absd[cerveau], 99.9)
    npz = {"noms": np.array([f"donnees_{k}" for k in range(len(ordre))])}
    for k, l in enumerate(ordre):
        idx = np.argwhere(lab == l)
        lo, hi = idx.min(0), idx.max(0) + 1
        bloc = np.where(lab[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] == l,
                        np.clip(absd[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] / norme, 0, 1), 0)
        npz[f"debut_{k}"] = lo
        npz[f"zone_{k}"] = np.round(bloc * 100).astype(np.uint8)
    return npz


def main():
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
        # sommes par groupe et par pli, combinées ensuite pour chaque pli
        par_pli = {}
        for g in (gA, gB):
            for pli in range(C.N_PLIS):
                s = hors_test[(hors_test["groupe"] == g) & (hors_test["pli"].astype(str) == str(pli))]
                pos = np.array([position[v] for v in s["index"]])
                par_pli[g, pli] = sommes(lisses, pos, s["age"].to_numpy())
        for pli in C.plis():
            garder = [p for p in range(C.N_PLIS) if str(p) != pli]
            sA, sB = (par_pli[gA, garder[0]], par_pli[gB, garder[0]])
            for p in garder[1:]:
                sA, sB = ajouter(sA, par_pli[gA, p]), ajouter(sB, par_pli[gB, p])
            d = d_corrige_age(sA, sB) * cerveau
            np.save(C.CARTES / f"d_{tache}_pli{pli}.npy", d.astype(np.float16))
            np.savez_compressed(C.CARTES / f"zones_donnees_{tache}_pli{pli}.npz", **zones_donnees(d, cerveau))
            print(f"{tache} pli {pli} : {sA['n']} {gA} / {sB['n']} {gB}, |d| max {np.abs(d).max():.2f}", flush=True)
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


if __name__ == "__main__":
    main()
