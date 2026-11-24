"""Une carte par méthode d'explicabilité, sur les mêmes coupes pour pouvoir les comparer.

Coupes fixes : sagittale, coronale et axiale passant par le centre de l'hippocampe gauche.
- methodes/zones_<méthode>.png : importance de chaque zone (divisée par le maximum de la
  méthode), peinte sur la zone ; le titre donne les 5 premières zones ;
- methodes/voxels_<méthode>_<classe>.png : carte au voxel signée, moyenne des sujets de la
  classe (rouge = pousse vers la maladie, bleu = vers le sain) ; _abs : |attribution| ;
- planche_zones.png et planche_voxels.png : toutes les méthodes, une ligne chacune.

    python explicabilite/06_figures_methodes.py --nom v1
"""
import argparse
import textwrap

import matplotlib
import nibabel as nib
import numpy as np
import pandas as pd

from commun_expl import C, Run, etiquettes_zones, peindre

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ORDRE = ["donnees_d", "selection_poids", "selection_frequence", "selection_gradxpoids",
         "attention_brute", "attention_rollout", "attention_gradient",
         "occlusion", "ig_features", "permutation", "voxels_ig", "voxels_gradxentree",
         "voxels_ig_aleatoire", "voxels_gradxentree_aleatoire"]


def coupes(vol, c):
    return [vol[c[0], :, :].T, vol[:, c[1], :].T, vol[:, :, c[2]].T]


def ligne(axes, fond, vol, c, titre, signe=False):
    """Dessine les 3 coupes d'un volume sur 3 axes ; renvoie l'image pour la barre de couleur."""
    # échelle : 99e centile des valeurs non nulles (quelques voxels extrêmes écraseraient tout) ;
    # on cache ce qui est sous 10 % de cette échelle
    nz = np.abs(vol[vol != 0])
    m = (np.percentile(nz, 99) if nz.size else 1) or 1
    for ax, f, v in zip(axes, coupes(fond, c), coupes(vol, c)):
        ax.imshow(f, cmap="gray", origin="lower")
        v = np.ma.masked_where(np.abs(v) < 0.1 * m, v)
        im = ax.imshow(v, origin="lower", alpha=0.85, cmap="RdBu_r" if signe else "YlOrRd",
                       vmin=-m if signe else 0, vmax=m)
        ax.axis("off")
    axes[0].text(0, 1.03, textwrap.fill(titre, 110), transform=axes[0].transAxes, fontsize=8, va="bottom")
    return im


def figure(volumes, titres, chemin, fond, c, signe):
    n = len(volumes)
    fig, ax = plt.subplots(n, 3, figsize=(10, 3.4 * n), squeeze=False,
                           gridspec_kw={"width_ratios": [217 / 168, 1, 1]})
    fig.subplots_adjust(left=0.01, right=0.9, bottom=0.01, top=1 - 0.4 / (3.4 * n), wspace=0.02, hspace=0.35)
    for r, (vol, titre, s) in enumerate(zip(volumes, titres, signe)):
        im = ligne(ax[r], fond, vol, c, titre, s)
        fig.colorbar(im, ax=ax[r, 2], fraction=0.05)
    fig.savefig(chemin, dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nom", required=True)
    args = p.parse_args()
    run = Run(args.nom)
    dos = run.dossier
    (dos / "methodes").mkdir(exist_ok=True)
    lab = etiquettes_zones()
    hippo = run.zones.index("hippocampus_G")
    c = np.median(np.array(np.nonzero(lab == hippo)), 1).astype(int)
    fond = np.load(C.PREPROCESSED / "volumes.npy", mmap_mode="r")[run.test["index"].to_numpy()[:40]].mean(0)

    # zones : une figure par méthode, puis la planche
    vols, titres = [], []
    for meth in ORDRE:
        f = dos / f"zones_{meth}.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f).set_index("zone").loc[run.zones]
        imp = df["importance"].clip(lower=0).to_numpy()
        vol = peindre(imp / (imp.max() or 1), lab)
        top = ", ".join(z.replace("_gyrus", "").replace("_division", "").replace("_cortex", "")
                        for z in df.sort_values("rang").index[:5])
        titre = f"{meth} — top 5 : {top}"
        figure([vol], [titre], dos / "methodes" / f"zones_{meth}.png", fond, c, [False])
        vols.append(vol)
        titres.append(titre)
    figure(vols, titres, dos / "planche_zones.png", fond, c, [False] * len(vols))
    print(f"{len(vols)} cartes de zones")

    # voxels : |attribution| et cartes signées par classe
    vols, titres, signe = [], [], []
    for m in ["ig", "gradxentree", "ig_aleatoire", "gradxentree_aleatoire"]:
        for suffixe, s in [("abs", False)] + [(cl, True) for cl in run.classes]:
            f = dos / f"voxels_{m}_{suffixe}.nii.gz"
            if not f.exists():
                continue
            vol = np.asarray(nib.load(str(f)).dataobj, np.float32)
            titre = (f"voxels {m} : |attribution| moyenne (max {vol.max():.1e})" if not s
                     else f"voxels {m} : moyenne des {suffixe} (rouge = vers la maladie, bleu = vers le sain)")
            figure([vol], [titre], dos / "methodes" / f"voxels_{m}_{suffixe}.png", fond, c, [s])
            vols.append(vol)
            titres.append(titre)
            signe.append(s)
    if vols:
        figure(vols, titres, dos / "planche_voxels.png", fond, c, signe)
    print(f"{len(vols)} cartes au voxel")


if __name__ == "__main__":
    main()
