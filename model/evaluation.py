"""Évaluation d'un run sur le test : le seul endroit où le test est lu.

Ensemble des 5 plis : moyenne des probabilités des 5 modèles. Intervalles de confiance à
95 % par bootstrap (scipy, 2 000 tirages, méthode des percentiles).
- binaire : accuracy équilibrée, AUC, sensibilité, spécificité ; et pour CN/AD, le modèle
  appliqué tel quel aux MCI du test (pMCI = positif) ;
- ordinal : classe = nombre de seuils franchis ; accuracy équilibrée à 4 classes (hasard
  0,25), kappa pondéré quadratique, part des prédictions exactes ou à une classe près,
  matrice de confusion ; score de gravité = somme des 3 probabilités cumulées, d'où les AUC
  CN/AD et sMCI/pMCI.
Validation : moyenne ± écart-type sur les 5 plis. Écrit runs/<nom>/resultats.json et .md.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import bootstrap
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix, roc_auc_score

import config as C


def binaire(y, p):
    pred = p >= 0.5
    return {"ba": balanced_accuracy_score(y, pred), "auc": roc_auc_score(y, p),
            "sens": pred[y == 1].mean(), "spec": 1 - pred[y == 0].mean()}


def ordinal(y, p):
    pred = (p > 0.5).sum(1)
    return {"ba4": balanced_accuracy_score(y, pred), "kappa": cohen_kappa_score(y, pred, weights="quadratic"),
            "a_une_classe_pres": np.mean(np.abs(pred - y) <= 1)}


def ic95(f, y, p, cle):
    """Intervalle de confiance à 95 % de f(y, p)[cle], par bootstrap sur les sujets."""
    r = bootstrap((np.arange(len(y)),), lambda i: f(y[i], p[i])[cle], vectorized=False, n_resamples=2000,
                  method="percentile", random_state=0)
    return [round(float(r.confidence_interval.low), 3), round(float(r.confidence_interval.high), 3)]


def charger_predictions(noms):
    """Prédictions des plis d'un run ; avec plusieurs runs (graines différentes), moyenne des
    probabilités des runs pour chaque pli (ensemble)."""
    par_run = [[json.loads(x.read_text()) for x in sorted((C.RUNS / n).glob("predictions_pli*.json"))] for n in noms]
    preds = par_run[0]
    for k, pr in enumerate(preds):
        for partie in [p for p in ("val", "test", "mci_test") if p in pr]:
            for tete in ["sans", "avec"]:
                pr[partie][f"p_{tete}"] = np.mean([r[k][partie][f"p_{tete}"] for r in par_run], 0).tolist()
    return preds


def evaluer(noms, sortie=None):
    """noms : un run, ou plusieurs runs à moyenner (résultats dans runs/<sortie>/)."""
    noms = [noms] if isinstance(noms, str) else noms
    nom = sortie or noms[0]
    dossier = C.RUNS / nom
    dossier.mkdir(parents=True, exist_ok=True)
    tache = json.loads((C.RUNS / noms[0] / "config.json").read_text())["tache"]
    f = ordinal if tache == "ordinal" else binaire
    preds = charger_predictions(noms)
    res, lignes = {}, [f"# Résultats du run `{nom}` ({tache}, {len(preds)} plis)", ""]
    for tete in ["sans", "avec"]:
        val = pd.DataFrame([f(np.array(pr["val"]["y"]), np.array(pr["val"][f"p_{tete}"])) for pr in preds])
        res[tete] = {"val": {k: [round(float(val[k].mean()), 3), round(float(val[k].std(ddof=0)), 3)] for k in val}}
        lignes += [f"## Tête {tete} âge/sexe", "",
                   "- validation : " + ", ".join(f"{k} {m} ± {s}" for k, (m, s) in res[tete]["val"].items())]
        for partie in [x for x in ("test", "mci_test") if x in preds[0]]:
            y = np.array(preds[0][partie]["y"])
            prob = np.mean([pr[partie][f"p_{tete}"] for pr in preds], 0)
            m = {k: round(float(v), 3) for k, v in f(y, prob).items()}
            m["ic95"] = {k: ic95(f, y, prob, k) for k in m}
            lignes.append(f"- **{partie}** : " + ", ".join(f"{k} {v} {m['ic95'][k]}" for k, v in m.items()
                                                           if k != "ic95"))
            if tache == "ordinal":
                gravite = prob.sum(1)
                cnad, mci = np.isin(y, [0, 3]), np.isin(y, [1, 2])
                m["auc_CN_AD"] = round(roc_auc_score(y[cnad] == 3, gravite[cnad]), 3)
                m["auc_sMCI_pMCI"] = round(roc_auc_score(y[mci] == 2, gravite[mci]), 3)
                m["gravite_moyenne"] = {c: round(float(gravite[y == i].mean()), 3)
                                        for i, c in enumerate(C.CLASSES[tache])}
                m["confusion"] = confusion_matrix(y, (prob > 0.5).sum(1), labels=range(4)).tolist()
                lignes += [f"- AUC du score de gravité : CN/AD {m['auc_CN_AD']}, sMCI/pMCI {m['auc_sMCI_pMCI']}",
                           f"- gravité moyenne par classe (0 à 3) : {m['gravite_moyenne']}", "",
                           "Matrice de confusion (lignes = vrai, colonnes = prédit) :", "```",
                           pd.DataFrame(m["confusion"], C.CLASSES[tache], C.CLASSES[tache]).to_string(), "```"]
            res[tete][partie] = m
        lignes.append("")
    (dossier / "resultats.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    (dossier / "resultats.md").write_text("\n".join(lignes))
    print("\n".join(lignes))
