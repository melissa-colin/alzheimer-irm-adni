"""Explicabilité sur tout le test d'un run (ou la validation), puis consensus entre méthodes :
une zone est sûre si elle est dans la première moitié des k zones gardées pour au moins `seuil`
des méthodes de décision.
On y compare le grading (ante hoc) et on tire les zones du test fort.
Sorties dans runs/<nom>/explicabilite/."""
import copy

import nibabel as nib
import numpy as np
import pandas as pd
import torch

import config as C
from donnees import charger_features, cible, sujets_pli
from explicabilite.methodes import METHODES_VOXELS, METHODES_ZONES, par_voxel, par_zone, permutation, vers_cerveau
from explicabilite.figures import etiquettes_zones, image, peindre, planche, plt
from model.entrainement import auc_zones

DECISION = ["attention_brute", "attention_rollout", "attention_gradient", "occlusion", "ig_features",
            "permutation", "voxels_ig", "voxels_gradxentree"]
REFERENCES = ["donnees_d", "selection_frequence", "selection_gradxpoids", "grading"]
NOMS = {"selection_frequence": "1 fréquence de sélection", "selection_gradxpoids": "2 gradient × poids",
        "attention_brute": "3 attention brute", "attention_rollout": "4 rollout",
        "attention_gradient": "5 attention × gradient", "occlusion": "6 occlusion", "permutation": "7 permutation",
        "ig_features": "8 IG (vecteurs)", "voxels_ig": "9 IG (voxels)", "voxels_gradxentree": "10 gradient × entrée",
        "donnees_d": "cartes de différence", "grading": "grading par zone"}   # numéros du tableau du rapport


def ecrire_zones(dos, zones, methode, importance, signee=None):
    df = pd.DataFrame({"zone": zones, "importance": importance})
    if signee is not None:
        df["signee"] = signee
    df["rang"] = df["importance"].rank(ascending=False, method="min").astype(int)
    df.sort_values("rang").to_csv(dos / f"zones_{methode}.csv", index=False)


def aleatoire(module, graine):
    torch.manual_seed(graine)
    m = copy.deepcopy(module)
    for sous in m.modules():
        if hasattr(sous, "reset_parameters"):
            sous.reset_parameters()
    return m.eval()


def lots(pred, partie):
    """Sujets à expliquer pour chaque pli : le test, ou la validation du pli."""
    charger = lambda df: np.load(C.PREPROCESSED / "volumes.npy", mmap_mode="r")[df["index"].to_numpy()]  # noqa: E731
    if partie == "test":
        test = sujets_pli(pred.sujets, pred.cfg.tache, 0)[2]
        volumes = charger(test)
        zones, par_pli = pred.entrees(volumes, test["age"].tolist(), test["sexe"].tolist())
        for P, e in zip(pred.plis, par_pli):
            yield P, e, zones, cible(test, pred.cfg.tache), volumes
    else:
        for k, P in enumerate(pred.plis):
            val = sujets_pli(pred.sujets, pred.cfg.tache, P.pli)[1]
            volumes = charger(val)
            zones, par_pli = pred.entrees(volumes, val["age"].tolist(), val["sexe"].tolist())
            yield P, par_pli[k], zones, cible(val, pred.cfg.tache), volumes


def expliquer_groupe(pred, controle=30, seuil=0.75, top_voxels=5, partie="test"):
    dos = C.RUNS / pred.nom / ("explicabilite" if partie == "test" else f"explicabilite_{partie}")
    dos.mkdir(parents=True, exist_ok=True)
    n_plis = len(pred.plis)
    res = {m: [] for m in METHODES_ZONES + ["selection_frequence", "permutation"]}
    vox = {(m + s): {"abs": 0, **{c: 0 for c in range(len(pred.classes))}, "zones": []}
           for m in METHODES_VOXELS for s in ["", "_aleatoire"]}
    for P, e, zones, y, volumes in lots(pred, partie):
        ref_vec, ref_cube = pred.references(P)
        for m, a in par_zone(P.modele, e.feats, e.sel, ref_vec, e.ages).items():
            res[m].append(a.cpu().numpy())
        with torch.no_grad():
            poids = P.modele.poids(e.sel)
        gardees = torch.zeros_like(poids).scatter(1, poids.topk(P.modele.transformer.k, 1).indices, 1)
        res["selection_frequence"].append(gardees.cpu().numpy())
        res["permutation"].append(permutation(P.modele, e.feats, e.sel, y, e.ages))
        modeles = [("", P.encodeur, P.modele, len(y))]
        if controle:
            modeles.append(("_aleatoire", aleatoire(P.encodeur, int(P.pli)), aleatoire(P.modele, int(P.pli)), controle))
        for s, enc, mod, n in modeles:
            for i in range(n):
                for m, a in par_voxel(enc, mod, zones.cubes([i]), e.sel[i:i + 1], ref_cube, e.ages[i:i + 1]).items():
                    v = vox[m + s]
                    v["zones"].append(a.flatten(1).sum(1).cpu().numpy())
                    vol = vers_cerveau(a, zones) / n_plis
                    v["abs"] = v["abs"] + np.abs(vol) / n
                    v[int(y[i])] = v[int(y[i])] + vol / (y[:n] == y[i]).sum()
        print(f"[explicabilité pli {P.pli}] fait", flush=True)

    for m, a in res.items():
        a = np.concatenate([np.atleast_2d(x) for x in a])
        ecrire_zones(dos, pred.zones, m, np.abs(a).mean(0) if m != "permutation" else a.mean(0),
                     a.mean(0) if m not in ("permutation", "selection_frequence") else None)
    for m, v in vox.items():
        z = np.array(v["zones"])
        ecrire_zones(dos, pred.zones, f"voxels_{m}", np.abs(z).mean(0), z.mean(0))
        nib.save(image(v["abs"]), dos / f"voxels_{m}_abs.nii.gz")
        for c, nom_c in enumerate(pred.classes):
            if np.ndim(v[c]):   # classe absente du contrôle
                nib.save(image(v[c]), dos / f"voxels_{m}_{nom_c}.nii.gz")
    grading(pred, dos)
    consensus(pred, dos, seuil, top_voxels)
    test_fort(dos)
    figures(pred, dos, volumes[:40].mean(0))


def grading(pred, dos):
    """Explication ante hoc : AUC de validation de chaque zone seule (tête par zone du CNN)."""
    a = [auc_zones(pred.cfg, P.pli, sujets_pli(pred.sujets, pred.cfg.tache, P.pli)[1],
                   charger_features(pred.cfg.cnn, P.pli)) for P in pred.plis]
    ecrire_zones(dos, pred.zones, "grading", np.mean(a, 0))


def test_fort(dos):
    """Zones sûres, 3 tirages au hasard de même taille parmi les zones utilisées, et autant de zones
    parmi les plus différentes dans les cartes de différence (avec ou sans les zones sûres), pour train.py --exclure."""
    consensus = pd.read_csv(dos / "consensus.csv")
    sures = consensus.query("statut == 'sûre'")["zone"]
    par_d = consensus.sort_values("rang_donnees_d")["zone"]
    frequence = pd.read_csv(dos / "zones_selection_frequence.csv", index_col="zone")["importance"]
    utilisees = frequence.index[frequence >= 0.5]
    rng = np.random.default_rng(0)
    lignes = ["sures " + ",".join(sures)]
    lignes += [f"hasard{i} " + ",".join(rng.choice(utilisees, len(sures), replace=False)) for i in range(3)]
    lignes.append("donnees " + ",".join(par_d[:len(sures)]))
    lignes.append("donnees_hors_sures " + ",".join(par_d[~par_d.isin(sures)][:len(sures)]))
    (dos / "zones_test_fort.txt").write_text("\n".join(lignes) + "\n")


def consensus(pred, dos, seuil, top_voxels):
    top = pred.cfg.k // 2   # première moitié des zones gardées
    taches = list(C.TACHES) if pred.ordinal else [pred.cfg.tache]
    scores = pd.read_csv(C.SCORES / "zones_scores.csv").set_index("nom").loc[pred.zones]
    ecrire_zones(dos, pred.zones, "donnees_d", np.mean([scores[f"score_{t}_plitous"] for t in taches], 0))
    imp = pd.DataFrame({m: pd.read_csv(dos / f"zones_{m}.csv").set_index("zone")["importance"]
                        for m in DECISION + REFERENCES}).loc[pred.zones]
    # les zones jamais gardées valent 0 partout
    gardees = imp["selection_frequence"] >= 0.5
    rho = imp[gardees].corr(method="spearman")
    rho.round(3).to_csv(dos / "accord_methodes.csv")

    rangs = imp.rank(ascending=False, method="min").astype(int)
    dans_top = rangs[DECISION] <= top
    tab = pd.DataFrame({"part_methodes": dans_top.mean(axis=1), "n_methodes": dans_top.sum(axis=1),
                        "rang_moyen": rangs[DECISION].mean(axis=1)})
    tab["statut"] = np.select([tab["part_methodes"] >= seuil, tab["n_methodes"] > 0], ["sûre", "discutée"], "écartée")
    tab = tab.join(rangs.add_prefix("rang_")).sort_values(["part_methodes", "rang_moyen"], ascending=[False, True])
    tab.index.name = "zone"
    tab.to_csv(dos / "consensus.csv")

    lab = etiquettes_zones()
    t = tab.loc[pred.zones]
    for nom, vol in [("consensus", t["part_methodes"]), ("zones_sures", t["statut"] == "sûre"),
                     ("zones_discutees", t["statut"] == "discutée")]:
        nib.save(image(peindre(vol, lab)), dos / f"{nom}.nii.gz")

    lignes = [f"# Explicabilité du run `{pred.nom}` : consensus entre méthodes", "",
              f"Top {top} par méthode ; zone sûre si dans le top d'au moins {seuil:.0%} des {len(DECISION)} "
              f"méthodes de décision ({', '.join(DECISION)}).", "", "## Zones sûres", ""]
    lignes += [f"- {z} : {r.n_methodes}/{len(DECISION)} méthodes, rang moyen {r.rang_moyen:.1f}, "
               f"rang données {r.rang_donnees_d}" for z, r in tab[tab["statut"] == "sûre"].iterrows()] or ["(aucune)"]
    lignes += ["", f"## Zones discutées (top {top} d'au moins 25 % des méthodes)", ""]
    lignes += [f"- {z} : {r.n_methodes}/{len(DECISION)} méthodes ("
               + ", ".join(m for m in DECISION if r[f"rang_{m}"] <= top) + ")"
               for z, r in tab[(tab["statut"] == "discutée") & (tab["part_methodes"] >= 0.25)].iterrows()]
    z = imp.index[gardees]
    lignes += ["", f"Grading (AUC de chaque zone seule, ante hoc) contre le rang moyen du consensus : Spearman "
               f"{imp.loc[z, 'grading'].corr(-tab.loc[z, 'rang_moyen'], method='spearman'):.2f}"]
    lignes += ["", f"## Accord entre méthodes (Spearman sur les {gardees.sum()} zones gardées)", "", "```",
               rho.round(2).to_string(), "```"]

    charger = lambda f: np.asarray(nib.load(str(dos / f)).dataobj)  # noqa: E731
    d = np.mean([np.abs(np.load(C.CARTES / f"d_{t}_plitous.npy").astype(np.float32)) for t in taches], 0)
    sources = {"ig": charger("voxels_ig_abs.nii.gz"), "gradxentree": charger("voxels_gradxentree_abs.nii.gz"),
               "donnees": d}
    vus = np.isin(lab, np.flatnonzero(gardees.to_numpy()))
    hauts = {k: (v >= np.percentile(v[lab >= 0], 100 - top_voxels)) & (lab >= 0) for k, v in sources.items()}
    accord = sum(h.astype(np.float32) for h in hauts.values())
    for nom, vol in [("voxels_accord", accord), ("voxels_surs", accord == 3),
                     ("voxels_modele_seul", hauts["ig"] & hauts["gradxentree"] & ~hauts["donnees"])]:
        nib.save(image(vol), dos / f"{nom}.nii.gz")
    corr = pd.DataFrame({k: v[vus] for k, v in sources.items()}).corr(method="spearman")
    par_zone_surs = pd.Series(lab[accord == 3]).map(dict(enumerate(pred.zones))).value_counts().head(10)
    r_alea = pd.Series(sources["ig"][vus]).corr(pd.Series(charger("voxels_ig_aleatoire_abs.nii.gz")[vus]),
                                                method="spearman")
    lignes += ["", "## Voxels", "",
               f"- Spearman sur les voxels des zones gardées : IG / gradient × entrée "
               f"{corr.loc['ig', 'gradxentree']:.2f}, IG / |d| des données {corr.loc['ig', 'donnees']:.2f}",
               f"- voxels dans le top {top_voxels:g} % des trois sources : {int((accord == 3).sum())} "
               f"({(accord == 3).sum() / hauts['ig'].sum():.0%} du top IG)",
               "- zones qui en contiennent le plus : " + ", ".join(f"{z} ({n})" for z, n in par_zone_surs.items()),
               f"- contrôle modèle aléatoire : Spearman IG vrai / IG aléatoire = {r_alea:.2f} "
               "(proche de 1 = carte qui ne dépend pas du modèle)"]
    (dos / "consensus.md").write_text("\n".join(lignes) + "\n")
    print("\n".join(lignes))


def figures(pred, dos, fond):
    (dos / "methodes").mkdir(exist_ok=True)
    lab = etiquettes_zones()
    cartes = []
    for f in sorted(dos.glob("zones_*.csv")):
        df = pd.read_csv(f).set_index("zone")
        imp = df["importance"].clip(lower=0).loc[pred.zones]
        cartes.append((f"{f.stem[6:]} : {', '.join(df.index[:4])}", peindre(imp / (imp.max() or 1), lab), False))
        planche([cartes[-1]], fond, dos / "methodes" / f"{f.stem}.png")
    planche(cartes, fond, dos / "planche_zones.png")

    cartes = []
    for f in sorted(dos.glob("voxels_*_*.nii.gz")):
        nom = f.name[:-7]
        if nom not in ("voxels_accord", "voxels_surs", "voxels_modele_seul"):
            cartes.append((nom, np.asarray(nib.load(str(f)).dataobj), not nom.endswith("_abs")))
            planche([cartes[-1]], fond, dos / "methodes" / f"{nom}.png")
    planche(cartes, fond, dos / "planche_voxels.png")

    charger = lambda f: np.asarray(nib.load(str(dos / f)).dataobj)  # noqa: E731
    planche([("part des méthodes (consensus)", charger("consensus.nii.gz"), False),
             ("zones sûres", charger("zones_sures.nii.gz"), False),
             ("voxels : nombre de sources d'accord (0 à 3)", charger("voxels_accord.nii.gz"), False),
             ("voxels sûrs (IG, gradient × entrée et données)", charger("voxels_surs.nii.gz"), False)],
            fond, dos / "consensus_coupes.png")

    rho = pd.read_csv(dos / "accord_methodes.csv", index_col=0)
    ordre = [m for m in NOMS if m in rho.index]
    rho = rho.loc[ordre, ordre].rename(index=NOMS, columns=NOMS)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(rho, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(rho)), rho.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(rho)), rho.index, fontsize=8)
    for (i, j), v in np.ndenumerate(rho.to_numpy()):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6)
    ax.set_title("Accord entre méthodes (Spearman sur les zones gardées)")
    fig.tight_layout()
    fig.savefig(dos / "accord_methodes.png", dpi=120)
    plt.close(fig)
