"""Étape 6 (4 classes, évaluation) : le seul endroit où le test du modèle ordinal est lu.

Ensemble des 5 plis : moyenne des probabilités cumulées P(classe > j), puis classe =
nombre de seuils franchis. Sur les 144 sujets étiquetés du test :
- accuracy équilibrée à 4 classes (hasard = 0,25), kappa pondéré quadratique, part des
  prédictions exactes ou à une classe près, matrice de confusion, IC 95 % par bootstrap ;
- score de gravité = somme des 3 probabilités cumulées (0 à 3), d'où deux AUC binaires :
  CN contre AD, et sMCI contre pMCI (cette fois appris, pas seulement transféré).

    python model/etape6_evaluation_ordinal.py --nom o1
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix, roc_auc_score

from commun import CLASSES_ORDINALES, RUNS


def indicateurs(y, pred):
    return {"ba4": float(balanced_accuracy_score(y, pred)),
            "kappa_quadratique": float(cohen_kappa_score(y, pred, weights="quadratic")),
            "a_une_classe_pres": float(np.mean(np.abs(pred - y) <= 1))}


def intervalle(y, pred, n=2000, graine=0):
    rng = np.random.default_rng(graine)
    tirages = [indicateurs(y[i], pred[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return {k: np.percentile([t[k] for t in tirages], [2.5, 97.5]).round(3).tolist() for k in tirages[0]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nom", required=True)
    args = p.parse_args()
    dossier = RUNS / args.nom
    preds = [json.loads(f.read_text()) for f in sorted(dossier.glob("predictions_pli*.json"))]
    res, lignes = {"plis": len(preds)}, [f"# Résultats ordinaux du run `{args.nom}`", ""]
    y = np.array(preds[0]["test"]["y"])
    for tete in ["sans", "avec"]:
        val = [indicateurs(np.array(pr["val"]["y"]), (np.array(pr["val"][f"p_cumul_{tete}"]) > 0.5).sum(1))
               for pr in preds]
        cumul = np.mean([pr["test"][f"p_cumul_{tete}"] for pr in preds], 0)
        pred = (cumul > 0.5).sum(1)
        gravite = cumul.sum(1)
        m = indicateurs(y, pred)
        cnad, mci = np.isin(y, [0, 3]), np.isin(y, [1, 2])
        res[tete] = {
            "val": {k: [round(float(np.mean([v[k] for v in val])), 3), round(float(np.std([v[k] for v in val])), 3)]
                    for k in val[0]},
            "test": {k: round(v, 3) for k, v in m.items()}, "test_ic95": intervalle(y, pred),
            "test_auc_CN_AD": round(float(roc_auc_score(y[cnad] == 3, gravite[cnad])), 3),
            "test_auc_sMCI_pMCI": round(float(roc_auc_score(y[mci] == 2, gravite[mci])), 3),
            "gravite_moyenne_par_classe": {c: round(float(gravite[y == i].mean()), 3)
                                          for i, c in enumerate(CLASSES_ORDINALES)},
            "matrice_confusion": confusion_matrix(y, pred, labels=range(4)).tolist(),
        }
        r = res[tete]
        lignes += [f"## Tête {tete} âge/sexe", "",
                   f"- validation : BA4 {r['val']['ba4'][0]} ± {r['val']['ba4'][1]}, "
                   f"kappa {r['val']['kappa_quadratique'][0]} ± {r['val']['kappa_quadratique'][1]}",
                   f"- **test : BA4 {r['test']['ba4']} [{r['test_ic95']['ba4'][0]} ; {r['test_ic95']['ba4'][1]}]**, "
                   f"kappa quadratique {r['test']['kappa_quadratique']} "
                   f"[{r['test_ic95']['kappa_quadratique'][0]} ; {r['test_ic95']['kappa_quadratique'][1]}], "
                   f"exact ou à une classe près {r['test']['a_une_classe_pres']}",
                   f"- AUC tirées du score de gravité : CN/AD {r['test_auc_CN_AD']}, sMCI/pMCI {r['test_auc_sMCI_pMCI']}",
                   f"- gravité moyenne par classe (0 à 3) : {r['gravite_moyenne_par_classe']}", "",
                   "Matrice de confusion (lignes = vrai, colonnes = prédit) :", "```",
                   pd.DataFrame(r["matrice_confusion"], index=CLASSES_ORDINALES,
                                columns=CLASSES_ORDINALES).to_string(), "```", ""]
    (dossier / "resultats_ordinal.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    (dossier / "resultats_ordinal.md").write_text("\n".join(lignes) + "\n")
    print("\n".join(lignes))


if __name__ == "__main__":
    main()
