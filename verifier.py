"""Vérifier les explications du modèle final, après expliquer.py sur le test et sur la validation :

    python expliquer.py CN_AD graine42 && python expliquer.py CN_AD graine42 val
    python verifier.py CN_AD [graine42]

Écrit dans runs/<tâche>/<run>/explicabilite/ :
- zones_test_fort.txt : zones à retirer pour le test fort (une ligne par tirage, pour train.py --exclure),
  trouvées sur la validation : zones de consensus, 5 tirages au hasard de même taille parmi les autres zones
  gardées, autant de zones parmi les mieux notées par les cartes de différence (avec ou sans le consensus) ;
- verification.md : délétion sans réentraînement, AUC par zone, accord avec les cartes, contrôle aléatoire.
"""
import copy
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, roc_auc_score

import config as C
from donnees import Zones, cible, sujets_pli
from expliquer import NOMS, VOTE, auc, par_voxel, vers_cerveau
from modele import encoder_tous
from predire import Predicteur


def score_cartes(pred):
    """Score des cartes de différence de chaque zone, moyenne des folds (et des deux tâches en ordinal)."""
    scores = pd.read_csv(C.SCORES / "zones_scores.csv").set_index("nom").loc[pred.zones]
    taches = list(C.TACHES) if pred.ordinal else [pred.tache]
    return pd.Series(np.mean([scores[f"score_{t}_pli{p}"] for t in taches for p in C.PLIS], 0), index=pred.zones)


def zones_test_fort(pred, val, cartes):
    cons = val["consensus"].query("statut == 'consensus'").index
    gardees = val["importances"].index[val["importances"]["frequence"] >= 0.5]
    autres = [z for z in gardees if z not in cons]
    par_d = cartes.sort_values(ascending=False).index
    rng = np.random.default_rng(0)
    tirages = {"consensus": list(cons)}
    tirages.update({f"hasard{i}": list(rng.choice(autres, len(cons), replace=False)) for i in range(5)})
    tirages["cartes"] = list(par_d[:len(cons)])
    tirages["cartes_hors_consensus"] = [z for z in par_d if z not in cons][:len(cons)]
    return tirages


@torch.no_grad()
def deletion(pred, val, cartes):
    """Retirer n zones au modèle final, au test : (a) poids de sélection mis à 0, d'autres zones prennent la
    place ; (b) vecteur remplacé par le vecteur moyen de l'entraînement. n = nombre de zones de consensus."""
    test = sujets_pli(pred.sujets, pred.tache, 0)[2]
    y = cible(test, pred.tache)
    volumes = np.load(C.PREPROCESSED / "volumes.npy", mmap_mode="r")[test["index"].to_numpy()]
    _, par_pli = pred.entrees(volumes, test["age"].tolist(), test["sexe"].tolist())
    refs = [pred.reference(P)[0] for P in pred.plis]
    Z = {z: i for i, z in enumerate(pred.zones)}

    def mesure(retirees, mode):
        probas = []
        for P, e, ref in zip(pred.plis, par_pli, refs):
            idx, masque, feats = [Z[z] for z in retirees], P.modele.masque.clone(), e.feats
            if mode == "a":
                P.modele.masque[idx] = 0
            else:
                feats = feats.clone()
                feats[:, idx] = ref[idx]
            probas.append(torch.sigmoid(P.modele(feats, e.sel, e.ages)[1]).cpu().numpy())
            P.modele.masque.copy_(masque)
        p = np.mean(probas, 0)
        if not pred.ordinal:
            return {"AUC": roc_auc_score(y, p)}
        pr = (p > 0.5).sum(1)
        return {"kappa": cohen_kappa_score(y, pr, weights="quadratic"), "BA4": balanced_accuracy_score(y, pr)}

    cons = val["consensus"]
    ordre = cons.sort_values(["part_methodes", "rang_moyen"], ascending=[False, True]).index
    n = int((cons["statut"] == "consensus").sum())
    utilisees = val["importances"].index[val["importances"]["frequence"] > 0]
    rng = np.random.default_rng(0)
    hasard = [list(rng.permutation(utilisees))[:n] for _ in range(20)]
    lignes = [f"## Délétion sans réentraînement (test, {n} zones de consensus de la validation)", "",
              "référence : " + ", ".join(f"{k} {v:.3f}" for k, v in mesure([], "a").items())]
    for mode, nom in [("a", "poids mis à 0"), ("b", "vecteur moyen")]:
        c, d = mesure(list(ordre[:n]), mode), mesure(list(cartes.sort_values(ascending=False).index[:n]), mode)
        h = [mesure(o, mode) for o in hasard]
        for k in c:
            hv = np.array([x[k] for x in h])
            lignes.append(f"- {nom}, {k} : consensus {c[k]:.3f}, hasard {hv.mean():.3f} "
                          f"[{hv.min():.3f} ; {hv.max():.3f}], cartes {d[k]:.3f}")
    return lignes


@torch.no_grad()
def auc_par_zone(pred):
    """AUC de chaque zone seule (tête par zone du CNN appliquée aux vecteurs du CNN final), validation de
    chaque fold, moyenne des folds."""
    aucs = []
    for P in pred.plis:
        val = sujets_pli(pred.sujets, pred.tache, P.pli)[1]
        volumes = np.load(C.PREPROCESSED / "volumes.npy", mmap_mode="r")[val["index"].to_numpy()]
        zones = Zones(torch.from_numpy(np.asarray(volumes)).to(C.DEVICE))
        h = encoder_tous(P.encodeur, zones, np.arange(len(val)))
        s = (P.encodeur.tete(h).squeeze(-1) + P.encodeur.biais_zone).cpu().numpy()
        aucs.append([auc(cible(val, pred.tache), z) for z in s.T])
    return pd.Series(np.mean(aucs, 0), index=pred.zones)


def aleatoire(module, graine=0):
    torch.manual_seed(graine)
    m = copy.deepcopy(module)
    for sous in m.modules():
        if hasattr(sous, "reset_parameters"):
            sous.reset_parameters()
    return m.eval()


def cartes_voxels(pred):
    """Cartes |IG| et |gradient × entrée| au voxel du modèle final, et |IG| d'un modèle aux poids réinitialisés,
    moyennes sur le test et les cinq folds."""
    test = sujets_pli(pred.sujets, pred.tache, 0)[2]
    volumes = np.load(C.PREPROCESSED / "volumes.npy", mmap_mode="r")[test["index"].to_numpy()]
    zones, par_pli = pred.entrees(volumes, test["age"].tolist(), test["sexe"].tolist())
    cartes = {"ig": 0, "gx": 0, "ig_aleatoire": 0}
    n = len(test) * len(pred.plis)
    for P, e in zip(pred.plis, par_pli):
        ref_cube = pred.reference(P)[1]
        enc_a, mod_a = aleatoire(P.encodeur), aleatoire(P.modele)
        for i in range(len(test)):
            cubes = zones.cubes([i])
            vrai = par_voxel(P.encodeur, P.modele, cubes, e.sel[i:i + 1], ref_cube, e.ages[i:i + 1])
            faux = par_voxel(enc_a, mod_a, cubes, e.sel[i:i + 1], ref_cube, e.ages[i:i + 1])
            cartes["ig"] = cartes["ig"] + np.abs(vers_cerveau(vrai["ig_voxels"], zones)) / n
            cartes["gx"] = cartes["gx"] + np.abs(vers_cerveau(vrai["gradient_entree"], zones)) / n
            cartes["ig_aleatoire"] = cartes["ig_aleatoire"] + np.abs(vers_cerveau(faux["ig_voxels"], zones)) / n
        print(f"fold {P.pli} : cartes au voxel faites", flush=True)
    return cartes


def carte_d(pred):
    """|d| de Cohen au voxel entre groupes extrêmes (CN/AD, et aussi sMCI/pMCI en ordinal), hors test."""
    test = sujets_pli(pred.sujets, pred.tache, 0)[2]
    hors_test = pred.sujets[~pred.sujets["index"].isin(test["index"])]
    volumes = np.load(C.PREPROCESSED / "volumes.npy", mmap_mode="r")
    d = []
    for a, b in ([C.TACHES[t] for t in C.TACHES] if pred.ordinal else [C.TACHES[pred.tache]]):
        stats = []
        for g in (a, b):
            idx = hors_test.loc[hors_test["groupe"] == g, "index"].to_numpy()
            s1 = s2 = 0
            for i in range(0, len(idx), 16):
                x = np.asarray(volumes[idx[i:i + 16]], np.float64)
                s1, s2 = s1 + x.sum(0), s2 + (x ** 2).sum(0)
            m = s1 / len(idx)
            stats.append((m, s2 / len(idx) - m ** 2, len(idx)))
        (m1, v1, n1), (m2, v2, n2) = stats
        d.append(np.abs(m2 - m1) / np.sqrt((n1 * v1 + n2 * v2) / (n1 + n2 - 2) + 1e-6))
    return np.mean(d, 0)


def main():
    tache, run = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "graine42")
    pred = Predicteur(tache, run)
    dos, dos_val = pred.dossier / "explicabilite", pred.dossier / "explicabilite_val"
    lire = lambda d: {"importances": pd.read_csv(d / "importances.csv", index_col="zone"),  # noqa: E731
                      "consensus": pd.read_csv(d / "consensus.csv", index_col=0)}
    test, val = lire(dos), lire(dos_val)
    cartes = score_cartes(pred)

    tirages = zones_test_fort(pred, val, cartes)
    (dos / "zones_test_fort.txt").write_text("".join(f"{k} {','.join(v)}\n" for k, v in tirages.items()))
    lignes = [f"# Vérification des explications, {tache}, {run}", ""] + deletion(pred, val, cartes)

    grading = auc_par_zone(pred)
    imp = test["importances"].assign(grading=grading, cartes=cartes)
    gardees = imp["frequence"] >= 0.5
    rho = imp[gardees].corr(method="spearman")
    rang = test["consensus"].loc[pred.zones, "rang_moyen"]
    lignes += ["", "## AUC par zone (validation)", "",
               "- en tête : " + ", ".join(f"{z} {v:.3f}" for z, v in grading.sort_values(ascending=False)[:6].items()),
               f"- Spearman avec le rang moyen du consensus (113 zones) : {spearmanr(grading, -rang)[0]:.2f}",
               f"- Spearman avec le score des cartes (113 zones) : {spearmanr(grading, cartes)[0]:.2f}",
               "", "## Accord avec les méthodes qui votent (zones gardées, Spearman)", ""]
    for m in list(NOMS) + ["grading", "cartes"]:
        r = rho.loc[m, [v for v in VOTE if v != m]]
        lignes.append(f"- {NOMS.get(m, m)} : moyenne {r.mean():.2f} [{r.min():.2f} ; {r.max():.2f}]")

    voxels = cartes_voxels(pred)
    d = carte_d(pred)
    vus = voxels["ig"] > 0
    r_alea = spearmanr(voxels["ig"][vus], voxels["ig_aleatoire"][vus])[0]
    haut = {k: v >= np.percentile(v[vus], 95) for k, v in [("ig", voxels["ig"]), ("gx", voxels["gx"]), ("d", d)]}
    commun = haut["ig"] & haut["gx"] & haut["d"] & vus
    lignes += ["", "## Voxels", "",
               f"- top 5 % des |IG| aussi dans le top 5 % de |gradient × entrée| et de |d| : "
               f"{commun.sum() / (haut['ig'] & vus).sum():.0%}",
               f"- contrôle aléatoire : Spearman |IG| vrai / |IG| aux poids réinitialisés = {r_alea:.2f}"]
    (dos / "verification.md").write_text("\n".join(lignes) + "\n")
    print("\n".join(lignes))


if __name__ == "__main__":
    main()
