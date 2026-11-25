"""Explicabilité pour UNE IRM : prédiction, importance des zones selon chaque méthode,
consensus, cartes au voxel sur l'IRM du sujet, le tout dans un PDF.

Les méthodes sont celles de explication.py, moyennées sur les 5 plis. Sens d'une zone :
signe des Integrated Gradients sur ses vecteurs (positif = pousse vers la maladie).
Une zone est « sûre » pour ce sujet si elle est dans le top N d'au moins `seuil` des
8 méthodes (6 par zone + 2 au voxel sommées par zone).
"""
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

import config as C
from explicabilite.methodes import METHODES_VOXELS, METHODES_ZONES, par_voxel, par_zone, vers_cerveau
from explicabilite.figures import etiquettes_zones, peindre, planche, plt
from model.prediction import decrire


def expliquer_sujet(pred, volume, nom, age=None, sexe=None, infos="", top=15, seuil=0.75):
    dos = C.RUNS / pred.nom / "explications"
    dos.mkdir(parents=True, exist_ok=True)
    ages, sexes = ([age], [sexe]) if age is not None else (None, None)
    prediction = pred.predire(volume[None], ages, sexes)
    zones, par_pli = pred.entrees(volume[None], ages, sexes)
    n = len(pred.plis)
    zone = {m: 0 for m in METHODES_ZONES + [f"voxels_{m}" for m in METHODES_VOXELS]}
    cartes = {m: 0 for m in METHODES_VOXELS}
    for P, e in zip(pred.plis, par_pli):
        ref_vec, ref_cube = pred.references(P)
        for m, a in par_zone(P.modele, e.feats, e.sel, ref_vec, pred.ordinal).items():
            zone[m] = zone[m] + a[0].cpu().numpy() / n
        for m, a in par_voxel(P.encodeur, P.modele, zones.cubes([0]), e.sel, ref_cube, pred.ordinal).items():
            zone[f"voxels_{m}"] = zone[f"voxels_{m}"] + a.flatten(1).sum(1).cpu().numpy() / n
            cartes[m] = cartes[m] + vers_cerveau(a, zones) / n

    signee = pd.DataFrame(zone, index=pred.zones)
    methodes = [m for m in signee if m != "selection_gradxpoids"]
    rangs = signee[methodes].abs().rank(ascending=False, method="min").astype(int)
    tab = pd.DataFrame({"part_methodes": (rangs <= top).mean(axis=1), "rang_moyen": rangs.mean(axis=1),
                        "sens": np.sign(signee["ig_features"])})
    tab["statut"] = np.select([tab["part_methodes"] >= seuil, tab["part_methodes"] > 0], ["sûre", "discutée"],
                              "écartée")
    tab = tab.join(rangs.add_prefix("rang_")).sort_values(["part_methodes", "rang_moyen"], ascending=[False, True])
    tab.index.name = "zone"
    tab.to_csv(dos / f"{nom}_zones.csv")

    with PdfPages(dos / f"{nom}.pdf") as pdf:
        # page 1 : prédiction et zones sûres
        fig = plt.figure(figsize=(8.3, 11.7))
        sures = tab[tab["statut"] == "sûre"]
        texte = [f"Explication du run « {pred.nom} » ({pred.cfg.tache}) pour {nom}", infos, "",
                 "Prédiction (moyenne des 5 modèles) :", *[f"  • {l}" for l in decrire(prediction, pred.classes,
                                                                                    pred.ordinal)],
                 "" if age is not None else "  (âge et sexe inconnus : seule la tête « image seule » compte)", "",
                 f"Zones sûres (top {top} d'au moins {seuil:.0%} des {len(methodes)} méthodes) :"]
        texte += [f"  • {z} : {'vers la maladie' if r.sens > 0 else 'vers le sain'}, "
                  f"{r.part_methodes:.0%} des méthodes, rang moyen {r.rang_moyen:.1f}" for z, r in sures.iterrows()]
        texte += ["", "Méthodes : " + ", ".join(methodes) + ".",
                  "Sens : signe des Integrated Gradients sur les vecteurs de la zone."]
        fig.text(0.06, 0.95, "\n".join(texte), va="top", fontsize=9, family="monospace", wrap=True)
        pdf.savefig(fig)
        plt.close(fig)

        # page 2 : rang de chaque zone dans chaque méthode, pour les 25 premières
        haut = tab.head(25)
        fig, ax = plt.subplots(figsize=(11.7, 8.3))
        r = haut[[f"rang_{m}" for m in methodes]].to_numpy()
        ax.imshow(np.minimum(r, 40), cmap="viridis_r", aspect="auto")
        for (i, j), v in np.ndenumerate(r):
            ax.text(j, i, v, ha="center", va="center", fontsize=7, color="w" if v < 20 else "k")
        ax.set_xticks(range(len(methodes)), methodes, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(len(haut)), [f"{z} ({'+' if s > 0 else '−'}) {p:.0%}" for z, s, p in
                                         zip(haut.index, haut["sens"], haut["part_methodes"])], fontsize=7)
        ax.set_title(f"Rang de chaque zone dans chaque méthode (1 = la plus importante)\n"
                     f"+ = vers la maladie, − = vers le sain ; "
                     f"% = part des méthodes qui la mettent dans leur top {top}",
                     fontsize=10)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # page 3 : cartes sur l'IRM du sujet
        lab = etiquettes_zones()
        t = tab.loc[pred.zones]
        fig = planche([("Integrated Gradients (rouge = vers la maladie, bleu = vers le sain)", cartes["ig"], True),
                       ("gradient × (IRM - référence)", cartes["gradxentree"], True),
                       ("part des méthodes qui mettent la zone dans leur top", peindre(t["part_methodes"], lab), False),
                       ("zones sûres", peindre(t["statut"] == "sûre", lab), False)], volume.astype(np.float32))
        pdf.savefig(fig)
        plt.close(fig)
    print("\n".join(decrire(prediction, pred.classes, pred.ordinal)))
    print(f"zones sûres : {', '.join(sures.index)}")
    print(f"rapport : {dos / (nom + '.pdf')}")
    return dos / f"{nom}.pdf"
