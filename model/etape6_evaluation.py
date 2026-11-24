"""Étape 6 (évaluation) : le seul endroit où le test est lu.

Pour un run de etape6_entrainement.py :
- validation : moyenne ± écart-type sur les 5 plis, pour chaque tête ;
- test : moyenne des probabilités des 5 modèles (ensemble), accuracy équilibrée, AUC,
  sensibilité, spécificité, et intervalle de confiance à 95 % par bootstrap (2 000 tirages) ;
- MCI du test (si tâche CN/AD) : le modèle CN/AD appliqué tel quel, pMCI = positif ;
- zones : fréquence à laquelle chaque zone est retenue et attention moyenne reçue,
  sur les sujets de la seconde classe du test (AD ou pMCI).
Écrit runs/<nom>/resultats.json et runs/<nom>/resultats.md.

    python model/etape6_evaluation.py --nom essai1
"""
import argparse
import json
from collections import defaultdict

import numpy as np

from commun import RUNS, metriques


def intervalle(y, p, n=2000, graine=0):
    rng = np.random.default_rng(graine)
    ba, auc = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        m = metriques(y[i], p[i])
        ba.append(m["ba"])
        auc.append(m["auc"])
    return {"ba_ic95": np.percentile(ba, [2.5, 97.5]).round(3).tolist(),
            "auc_ic95": np.percentile(auc, [2.5, 97.5]).round(3).tolist()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nom", required=True)
    args = p.parse_args()
    dossier = RUNS / args.nom
    preds = [json.loads(f.read_text()) for f in sorted(dossier.glob("predictions_pli*.json"))]
    res = {"plis": len(preds)}

    for tete in ["sans", "avec"]:
        val = [metriques(pr["val"]["y"], pr["val"][f"p_{tete}"]) for pr in preds]
        res[f"val_{tete}"] = {m: [round(float(np.mean([v[m] for v in val])), 3),
                                  round(float(np.std([v[m] for v in val])), 3)] for m in val[0]}
        for partie in [k for k in ("test", "mci_test") if k in preds[0]]:
            y = np.array(preds[0][partie]["y"])
            prob = np.mean([pr[partie][f"p_{tete}"] for pr in preds], 0)
            res[f"{partie}_{tete}"] = {**{k: round(v, 3) for k, v in metriques(y, prob).items()}, **intervalle(y, prob)}

    # zones retenues et attention, sur la seconde classe du test
    zones = preds[0]["zones"]
    compte, attention = defaultdict(int), defaultdict(list)
    n_sujets = 0
    for pr in preds:
        t = pr["test"]
        for yi, gardees, att in zip(t["y"], t["zones_gardees"], t["attention"]):
            if yi != 1:
                continue
            n_sujets += 1
            for z, a in zip(gardees, att):
                compte[zones[z]] += 1
                attention[zones[z]].append(a)
    classement = sorted(compte, key=lambda z: -compte[z])
    res["zones"] = [{"zone": z, "frequence": round(compte[z] / n_sujets, 3),
                     "attention_moyenne": round(float(np.mean(attention[z])), 4)} for z in classement]
    (dossier / "resultats.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))

    lignes = [f"# Résultats du run `{args.nom}`", "",
              "| | val BA (moy ± é.-t.) | val AUC | test BA [IC 95 %] | test AUC [IC 95 %] | sens | spéc |",
              "|---|---|---|---|---|---|---|"]
    for tete, nom in [("sans", "tête sans âge/sexe"), ("avec", "tête avec âge/sexe")]:
        v, t = res[f"val_{tete}"], res[f"test_{tete}"]
        lignes.append(f"| {nom} | {v['ba'][0]} ± {v['ba'][1]} | {v['auc'][0]} ± {v['auc'][1]} | "
                      f"{t['ba']} [{t['ba_ic95'][0]} ; {t['ba_ic95'][1]}] | "
                      f"{t['auc']} [{t['auc_ic95'][0]} ; {t['auc_ic95'][1]}] | {t['sens']} | {t['spec']} |")
    if "mci_test_sans" in res:
        lignes += ["", "MCI du test, modèle CN/AD appliqué tel quel (pMCI = positif) :", ""]
        for tete in ["sans", "avec"]:
            m = res[f"mci_test_{tete}"]
            lignes.append(f"- tête {tete} : BA {m['ba']} [{m['ba_ic95'][0]} ; {m['ba_ic95'][1]}], "
                          f"AUC {m['auc']} [{m['auc_ic95'][0]} ; {m['auc_ic95'][1]}]")
    lignes += ["", "Zones les plus souvent retenues (seconde classe du test) :", "",
               "| zone | fréquence | attention moyenne |", "|---|---|---|"]
    lignes += [f"| {z['zone']} | {z['frequence']} | {z['attention_moyenne']} |" for z in res["zones"][:15]]
    (dossier / "resultats.md").write_text("\n".join(lignes) + "\n")
    print("\n".join(lignes))


if __name__ == "__main__":
    main()
