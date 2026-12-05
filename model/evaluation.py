"""Évaluation d'un run sur le test : le seul endroit où le test est lu.

Ensemble des 5 plis (et des graines si plusieurs runs) : moyenne des probabilités. IC à
95 % par bootstrap (scipy, 2 000 tirages, percentiles).
- binaire : accuracy équilibrée, AUC, sensibilité, spécificité ; pour CN/AD, le modèle est
  aussi appliqué tel quel aux MCI du test (pMCI = positif) ;
- ordinal : classe = nombre de seuils franchis ; accuracy équilibrée à 4 classes, kappa
  pondéré quadratique, part des prédictions à une classe près, matrice de confusion ; score
  de gravité = somme des 3 probabilités cumulées, d'où les AUC CN/AD et sMCI/pMCI.
Validation : moyenne ± écart-type sur les 5 plis. Écrit runs/<nom>/resultats.json et .md.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import bootstrap
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix, roc_auc_score

import config as C


def aucs_gravite(y, s):
    """Ordinal (y de 0 à 3) : AUC CN/AD et AUC sMCI/pMCI d'un score de gravité."""
    cnad, mci = np.isin(y, [0, 3]), np.isin(y, [1, 2])
    return roc_auc_score(y[cnad] == 3, s[cnad]), roc_auc_score(y[mci] == 2, s[mci])


def auc(y, s):
    """AUC en binaire ; en ordinal, moyenne des AUC CN/AD et sMCI/pMCI."""
    return np.mean(aucs_gravite(y, s)) if y.max() > 1 else roc_auc_score(y, s)


def binaire(y, p):
    pred = p >= 0.5
    return {"ba": balanced_accuracy_score(y, pred), "auc": roc_auc_score(y, p),
            "sens": pred[y == 1].mean(), "spec": 1 - pred[y == 0].mean()}


def ordinal(y, p):
    pred = (p > 0.5).sum(1)
    return {"ba4": balanced_accuracy_score(y, pred), "kappa": cohen_kappa_score(y, pred, weights="quadratic"),
            "a_une_classe_pres": np.mean(np.abs(pred - y) <= 1)}


def ic95(f, y, p, cle):
    r = bootstrap((np.arange(len(y)),), lambda i: f(y[i], p[i])[cle], vectorized=False, n_resamples=2000,
                  method="percentile", random_state=0)
    return [round(float(r.confidence_interval.low), 3), round(float(r.confidence_interval.high), 3)]


def evaluer(noms, sortie=None):
    """noms : un run, ou plusieurs runs (graines) dont on moyenne les probabilités."""
    dossier = C.RUNS / (sortie or "_".join(noms))
    dossier.mkdir(parents=True, exist_ok=True)
    tache = C.config_run(noms[0]).tache
    f = ordinal if tache == "ordinal" else binaire
    runs = [[json.loads(x.read_text()) for x in sorted((C.RUNS / n).glob("predictions_pli*.json"))] for n in noms]
    res, lignes = {}, [f"# Résultats de `{dossier.name}` ({tache})", ""]
    for tete in ["sans", "avec"]:
        # p[partie][k] : probabilités du pli k, moyennées sur les runs
        p = {partie: [np.mean([r[k][partie][f"p_{tete}"] for r in runs], 0) for k in range(len(runs[0]))]
             for partie in runs[0][0] if partie in ("val", "test", "mci_test")}
        val = pd.DataFrame([f(np.array(pr["val"]["y"]), pv) for pr, pv in zip(runs[0], p["val"])])
        res[tete] = {"val": {k: [round(float(val[k].mean()), 3), round(float(val[k].std(ddof=0)), 3)] for k in val}}
        lignes += [f"## Tête {tete} âge/sexe", "",
                   "- validation : " + ", ".join(f"{k} {m} ± {e}" for k, (m, e) in res[tete]["val"].items())]
        for partie in [x for x in ("test", "mci_test") if x in p]:
            y, prob = np.array(runs[0][0][partie]["y"]), np.mean(p[partie], 0)
            m = {k: round(float(v), 3) for k, v in f(y, prob).items()}
            m["ic95"] = {k: ic95(f, y, prob, k) for k in m}
            lignes.append(f"- **{partie}** : " + ", ".join(f"{k} {m[k]} {m['ic95'][k]}" for k in m["ic95"]))
            if tache == "ordinal":
                gravite = prob.sum(1)
                m["auc_CN_AD"], m["auc_sMCI_pMCI"] = (round(float(a), 3) for a in aucs_gravite(y, gravite))
                m["gravite_moyenne"] = {c: round(float(gravite[y == i].mean()), 3)
                                        for i, c in enumerate(C.CLASSES[tache])}
                m["confusion"] = confusion_matrix(y, (prob > 0.5).sum(1)).tolist()
                lignes += [f"- AUC du score de gravité : CN/AD {m['auc_CN_AD']}, sMCI/pMCI {m['auc_sMCI_pMCI']}",
                           f"- gravité moyenne par classe (0 à 3) : {m['gravite_moyenne']}", "",
                           "Matrice de confusion (lignes = vrai, colonnes = prédit) :", "```",
                           pd.DataFrame(m["confusion"], C.CLASSES[tache], C.CLASSES[tache]).to_string(), "```"]
            res[tete][partie] = m
        lignes.append("")
    (dossier / "resultats.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    (dossier / "resultats.md").write_text("\n".join(lignes))
    print("\n".join(lignes))
