"""Consensus entre les méthodes d'explicabilité : zones sûres, zones discutées, masques.

Les méthodes d'explicabilité se contredisent souvent (Krishna et al., « disagreement
problem ») : on ne croit une zone importante que si plusieurs méthodes indépendantes le
disent. Lit les zones_<méthode>.csv de runs/<nom>/explicabilite/ et produit :

Au niveau des zones
- accord_methodes.csv / .png : corrélation de Spearman entre les classements des méthodes,
  calculée sur les zones gardées par le sélecteur pour au moins la moitié des sujets (les
  autres valent 0 partout : sur les 113 zones, l'accord serait gonflé par ces zéros) ;
  accord_methodes_113_zones.csv : la même chose sur toutes les zones, pour comparaison ;
- consensus.csv : pour chaque zone, part des méthodes « de décision » qui la mettent dans
  leur top N, rang moyen, et statut :
    sûre      : dans le top N d'au moins --seuil des méthodes de décision ;
    discutée  : dans le top N d'au moins une méthode, mais pas assez pour être sûre ;
    écartée   : dans aucun top N ;
  plus, en référence, le classement des données seules (d de Cohen des cartes de
  différence) et du sélecteur (où le modèle regarde), qui ne votent pas ;
- consensus.nii.gz (part des méthodes, peinte sur les zones), zones_sures.nii.gz,
  zones_discutees.nii.gz : masques dans l'espace MNI 1 mm (ITK-SNAP, nilearn).

Au niveau des voxels (si 04_voxels.py a tourné)
- voxels_accord.nii.gz : nombre de sources (IG, gradient × entrée, |d| des données) qui
  mettent le voxel dans leur top --top_voxels % ; voxels_surs.nii.gz : les trois ;
  voxels_modele_seul.nii.gz : les deux méthodes du modèle mais pas les données (ce que le
  modèle utilise sans que la différence de groupe soit forte : à regarder de près).
- si le contrôle --aleatoire existe : corrélation entre la carte du vrai modèle et celle
  du modèle aléatoire (une valeur proche de 1 rendrait la carte suspecte).

    python explicabilite/05_consensus.py --nom v1
"""
import argparse

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from commun_expl import C, Run, ecrire_nifti, etiquettes_zones, peindre

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DECISION = ["attention_brute", "attention_rollout", "attention_gradient", "occlusion", "ig_features",
            "permutation", "voxels_ig", "voxels_gradxentree"]
REFERENCES = ["donnees_d", "selection_frequence", "selection_poids", "selection_gradxpoids"]


def score_donnees(run):
    """Classement des zones par les données seules : score de pertinence (|d| pondéré) du pré-traitement."""
    scores = pd.read_csv(C.SCORES / "zones_scores.csv").set_index("nom").loc[run.zones]
    taches = list(C.TACHES) if run.ordinal else [run.cfg.tache]
    return np.mean([scores[f"score_{t}_plitous"] for t in taches], 0)


def carte_d(run):
    taches = list(C.TACHES) if run.ordinal else [run.cfg.tache]
    d = np.mean([np.abs(np.load(C.CARTES / f"d_{t}_plitous.npy")) for t in taches], 0)
    return d[C.RECADRAGE] if d.shape == tuple(C.GRILLE_ORIGINE) else d


def figure_coupes(volumes, titres, chemin, fond):
    coupes = [(lambda v, i: v[i, :, :].T, 0), (lambda v, i: v[:, i, :].T, 1), (lambda v, i: v[:, :, i].T, 2)]
    fig, ax = plt.subplots(len(volumes), 3, figsize=(10, 3.3 * len(volumes)), squeeze=False)
    for r, (vol, titre) in enumerate(zip(volumes, titres)):
        # coupes centrées sur les voxels les plus forts, côté gauche (x < milieu) pour l'hémisphère
        forts = np.array(np.nonzero(vol >= 0.75 * vol.max())) if vol.any() else None
        centre = (np.median(forts, 1).astype(int) if forts is not None else np.array(vol.shape) // 2)
        if forts is not None:
            gauche = forts[:, forts[0] < vol.shape[0] // 2]
            centre[0] = int(np.median(gauche[0])) if gauche.size else centre[0]
        for c, (coupe, axe) in enumerate(coupes):
            ax[r, c].imshow(coupe(fond, centre[axe]), cmap="gray", origin="lower")
            v = np.ma.masked_where(coupe(vol, centre[axe]) == 0, coupe(vol, centre[axe]))
            im = ax[r, c].imshow(v, cmap="YlOrRd", origin="lower", alpha=0.8, vmin=0,
                                vmax=max(vol.max(), 1e-9))
            ax[r, c].axis("off")
        ax[r, 0].set_title(titre, loc="left", fontsize=10)
        fig.colorbar(im, ax=ax[r, 2], fraction=0.04)
    fig.tight_layout()
    fig.savefig(chemin, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nom", required=True)
    p.add_argument("--top", type=int, default=15, help="taille du top N par méthode")
    p.add_argument("--seuil", type=float, default=0.75, help="part des méthodes pour qu'une zone soit sûre")
    p.add_argument("--top_voxels", type=float, default=5, help="pourcentage de voxels gardés par source")
    args = p.parse_args()
    run = Run(args.nom)
    dos = run.dossier
    run.ecrire_zones("donnees_d", score_donnees(run), info="données seules (d de Cohen) ;")

    imp = {}
    for meth in DECISION + REFERENCES:
        f = dos / f"zones_{meth}.csv"
        if f.exists():
            imp[meth] = pd.read_csv(f).set_index("zone").loc[run.zones, "importance"].to_numpy()
    decision = [m for m in DECISION if m in imp]
    print(f"méthodes de décision : {decision}\nréférences : {[m for m in REFERENCES if m in imp]}")

    # accord entre méthodes, sur les zones gardées (et sur les 113 pour comparaison)
    noms = list(imp)
    gardees = imp["selection_frequence"] >= 0.5 if "selection_frequence" in imp else np.ones(len(run.zones), bool)

    def accord(masque):
        return pd.DataFrame([[spearmanr(imp[a][masque], imp[b][masque])[0] for b in noms] for a in noms],
                            index=noms, columns=noms)
    accord(np.ones(len(run.zones), bool)).round(3).to_csv(dos / "accord_methodes_113_zones.csv")
    rho = accord(gardees)
    rho.round(3).to_csv(dos / "accord_methodes.csv")
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(rho, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(noms)), noms, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(noms)), noms, fontsize=8)
    for i in range(len(noms)):
        for j in range(len(noms)):
            ax.text(j, i, f"{rho.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
    ax.set_title(f"Accord entre méthodes (Spearman sur les {gardees.sum()} zones gardées)")
    fig.tight_layout()
    fig.savefig(dos / "accord_methodes.png", dpi=130)
    plt.close(fig)

    # consensus des zones
    rangs = pd.DataFrame({m: pd.Series(imp[m]).rank(ascending=False, method="min").to_numpy() for m in imp},
                         index=run.zones)
    dans_top = rangs[decision] <= args.top
    tab = pd.DataFrame({"part_methodes": dans_top.mean(axis=1), "n_methodes": dans_top.sum(axis=1),
                        "rang_moyen": rangs[decision].mean(axis=1)})
    tab["statut"] = np.where(tab["part_methodes"] >= args.seuil, "sûre",
                             np.where(tab["n_methodes"] > 0, "discutée", "écartée"))
    for m in REFERENCES:
        if m in rangs:
            tab[f"rang_{m}"] = rangs[m].astype(int)
    for m in decision:
        tab[f"rang_{m}"] = rangs[m].astype(int)
    tab = tab.sort_values(["part_methodes", "rang_moyen"], ascending=[False, True])
    tab.index.name = "zone"
    tab.to_csv(dos / "consensus.csv")

    lab = etiquettes_zones()
    part = tab.loc[run.zones, "part_methodes"].to_numpy()
    statut = tab.loc[run.zones, "statut"].to_numpy()
    vol_part = peindre(part, lab)
    vol_sures = peindre(statut == "sûre", lab)
    vol_disc = peindre(statut == "discutée", lab)
    ecrire_nifti(vol_part, dos / "consensus.nii.gz")
    ecrire_nifti(vol_sures, dos / "zones_sures.nii.gz")
    ecrire_nifti(vol_disc, dos / "zones_discutees.nii.gz")

    # figure : top 30 des zones, une ligne par méthode
    top30 = tab.head(30)
    fig, ax = plt.subplots(figsize=(11, 6))
    m_top = (rangs.loc[top30.index, decision] <= args.top).T.astype(float)
    ax.imshow(m_top, cmap="Greens", aspect="auto", vmin=0, vmax=1.3)
    ax.set_xticks(range(len(top30)), top30.index, rotation=70, ha="right", fontsize=7)
    ax.set_yticks(range(len(decision)), decision, fontsize=8)
    for j, (z, r) in enumerate(top30.iterrows()):
        ax.text(j, -0.8, f"{r['part_methodes']:.0%}", ha="center", fontsize=6)
    ax.set_title(f"Zones dans le top {args.top} de chaque méthode (vert) ; % = part des méthodes", pad=18)
    fig.tight_layout()
    fig.savefig(dos / "consensus_zones.png", dpi=130)
    plt.close(fig)

    fond = np.load(C.PREPROCESSED / "volumes.npy", mmap_mode="r")[run.test["index"].to_numpy()[:40]].mean(0)
    volumes, titres = [vol_part, vol_sures], ["part des méthodes (consensus)", "zones sûres"]
    lignes = [f"# Explicabilité du run `{run.nom}` : consensus entre méthodes", "",
              f"Sortie expliquée : {'score de gravité (ordinal)' if run.ordinal else 'logit de P(AD), tête sans âge/sexe'}. "
              f"Top {args.top} par méthode ; zone sûre si dans le top de ≥ {args.seuil:.0%} des {len(decision)} "
              f"méthodes de décision ({', '.join(decision)}).", "",
              "## Zones sûres", ""]
    sures = tab[tab["statut"] == "sûre"]
    lignes += [f"- {z} : {r['n_methodes']}/{len(decision)} méthodes, rang moyen {r['rang_moyen']:.1f}"
               + (f", rang données {r['rang_donnees_d']}" if "rang_donnees_d" in r else "")
               for z, r in sures.iterrows()] or ["(aucune)"]
    disc = tab[(tab["statut"] == "discutée") & (tab["part_methodes"] >= 0.25)]
    lignes += ["", "## Zones discutées (top N d'au moins 25 % des méthodes)", ""]
    lignes += [f"- {z} : {r['n_methodes']}/{len(decision)} méthodes ("
               + ", ".join(m for m in decision if r[f'rang_{m}'] <= args.top) + ")"
               for z, r in disc.iterrows()] or ["(aucune)"]
    lignes += ["", f"## Accord entre méthodes (Spearman sur les {gardees.sum()} zones gardées pour ≥ 50 % des sujets)",
               "", "```", rho.round(2).to_string(), "```"]

    # voxels
    f_ig, f_gx = dos / "voxels_ig_abs.npy", dos / "voxels_gradxentree_abs.npy"
    if f_ig.exists() and f_gx.exists():
        ig, gx, d = np.load(f_ig), np.load(f_gx), carte_d(run)
        dans_zones = lab >= 0
        hauts = []
        for v in (ig, gx, d):
            s = np.percentile(v[dans_zones], 100 - args.top_voxels)
            hauts.append((v >= s) & dans_zones)
        accord = np.sum(hauts, 0).astype(np.float32)
        surs = (accord == 3).astype(np.float32)
        modele_seul = (hauts[0] & hauts[1] & ~hauts[2]).astype(np.float32)
        ecrire_nifti(accord, dos / "voxels_accord.nii.gz")
        ecrire_nifti(surs, dos / "voxels_surs.nii.gz")
        ecrire_nifti(modele_seul, dos / "voxels_modele_seul.nii.gz")
        vus = np.isin(lab, np.flatnonzero(gardees))       # voxels des zones gardées
        r_ig_gx = spearmanr(ig[vus], gx[vus])[0]
        r_ig_d = spearmanr(ig[vus], d[vus])[0]
        n_surs = int(surs.sum())
        par_zone = pd.Series(lab[surs > 0]).map(dict(enumerate(run.zones))).value_counts().head(10)
        lignes += ["", "## Voxels", "",
                   f"- Spearman sur les voxels des zones gardées : IG / gradient × entrée {r_ig_gx:.2f} ; "
                   f"IG / |d| des données {r_ig_d:.2f}",
                   f"- voxels dans le top {args.top_voxels:g} % des trois sources : {n_surs} "
                   f"({n_surs / max(hauts[0].sum(), 1):.0%} du top IG)",
                   "- zones qui en contiennent le plus : "
                   + ", ".join(f"{z} ({n})" for z, n in par_zone.items())]
        f_al = dos / "voxels_ig_aleatoire_abs.npy"
        if f_al.exists():
            r_al = spearmanr(ig[vus], np.load(f_al)[vus])[0]
            lignes.append(f"- contrôle modèle aléatoire : Spearman IG vrai / IG aléatoire = {r_al:.2f} "
                          "(proche de 1 = carte qui ne dépend pas du modèle)")
        volumes += [accord, surs]
        titres += ["voxels : nombre de sources d'accord (0 à 3)", "voxels sûrs (IG, grad × entrée et données)"]
    figure_coupes(volumes, titres, dos / "consensus_coupes.png", fond)
    (dos / "consensus.md").write_text("\n".join(lignes) + "\n")
    print("\n".join(lignes))


if __name__ == "__main__":
    main()
