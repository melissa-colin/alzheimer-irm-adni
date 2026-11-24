"""Baseline 4 classes sans entraînement : CN < sMCI < pMCI < AD par 3 seuils sur P(AD).

Le modèle CN/AD d'un run (etape6_entrainement.py) donne un score P(AD). Si la maladie
progresse CN -> sMCI -> pMCI -> AD, ce score devrait suivre cet ordre ; on le coupe en
4 classes avec 3 seuils.

- Seuils choisis sans le test, sur les sujets hors test : pour les CN et AD, le score du
  modèle dont ils étaient la validation (jamais vus à l'entraînement) ; pour les sMCI et
  pMCI, la moyenne des 5 modèles (aucun ne les a vus). Les seuils maximisent l'accuracy
  équilibrée à 4 classes (grille sur les quantiles du score).
- Évaluation sur les 144 sujets étiquetés du test : moyenne des 5 modèles, comme pour
  le CN/AD. Accuracy équilibrée (hasard = 0,25), kappa pondéré quadratique (pénalise plus
  une erreur de deux classes qu'une erreur d'une classe), matrice de confusion.

    python model/quatre_classes_seuils.py --nom v1
"""
import argparse
import itertools
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix

from commun import C, RUNS
from etape3_selection import SelecteurZones, entrees_selection
from etape4_transformer import TransformerZones
from etape5_tetes import DeuxTetes, ModeleComplet
from etape6_entrainement import charger_features

CLASSES = ["CN", "sMCI", "pMCI", "AD"]


@torch.no_grad()
def scores_pli(cfg, pli, sujets):
    """P(AD) des deux têtes pour les 817 sujets, avec le modèle du pli."""
    feats, zones = charger_features(cfg.cnn, pli, sujets)
    hors_test = sujets[sujets["groupe"].isin(C.TACHES[cfg.tache]) & (sujets["split"] != "test")]
    train = hors_test[hors_test["pli"].astype(str) != str(pli)]
    sel = entrees_selection(sujets, zones, cfg.tache, pli, train["index"].to_numpy())
    age = (sujets["age"].to_numpy() - train["age"].mean()) / train["age"].std()
    age_sexe = np.stack([age, sujets["sexe"].to_numpy() * 2.0 - 1], 1).astype(np.float32)
    modele = ModeleComplet(SelecteurZones(sel.shape[-1]),
                           TransformerZones(len(zones), feats.shape[-1], d=cfg.d, couches=cfg.couches,
                                            tetes=cfg.tetes, k=cfg.k, dropout=cfg.dropout),
                           DeuxTetes(cfg.d, dropout=cfg.dropout))
    modele.load_state_dict(torch.load(RUNS / cfg.nom / f"modele_pli{pli}.pt", map_location="cpu"))
    modele.eval()
    sans, avec, _ = modele(torch.as_tensor(feats).float(), torch.as_tensor(sel), torch.as_tensor(age_sexe))
    return torch.sigmoid(sans).numpy(), torch.sigmoid(avec).numpy()


def couper(score, seuils):
    return np.searchsorted(np.asarray(seuils), score, side="right")


def meilleurs_seuils(score, y, n=60):
    grille = np.unique(np.quantile(score, np.linspace(0.02, 0.98, n)))
    meilleur = (-1, None)
    for s in itertools.combinations(grille, 3):
        ba = balanced_accuracy_score(y, couper(score, s))
        if ba > meilleur[0]:
            meilleur = (ba, s)
    return meilleur


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nom", default="v1")
    args = p.parse_args()
    cfg = SimpleNamespace(**json.loads((RUNS / args.nom / "config.json").read_text()))
    sujets = C.charger_sujets()
    plis = cfg.plis.split(",")
    tous = {pli: scores_pli(cfg, pli, sujets) for pli in plis}
    etiq = sujets[sujets["groupe"].isin(CLASSES)].copy()
    etiq["y"] = etiq["groupe"].map({c: i for i, c in enumerate(CLASSES)})
    res = {}
    for t, tete in enumerate(["sans", "avec"]):
        ens = np.mean([tous[pli][t] for pli in plis], 0)
        # score hors test : hors pli pour CN/AD, moyenne des plis pour les MCI
        score = ens[etiq["index"].to_numpy()].copy()
        for j, (_, r) in enumerate(etiq.iterrows()):
            if r["groupe"] in ("CN", "AD") and r["split"] != "test":
                score[j] = tous[str(r["pli"])][t][r["index"]]
        etiq[f"score_{tete}"] = score
        ajust = etiq[etiq["split"] != "test"]
        test = etiq[etiq["split"] == "test"]
        ba_ajust, seuils = meilleurs_seuils(ajust[f"score_{tete}"].to_numpy(), ajust["y"].to_numpy())
        pred = couper(test[f"score_{tete}"].to_numpy(), seuils)
        y = test["y"].to_numpy()
        res[tete] = {
            "seuils": [round(float(s), 4) for s in seuils],
            "ba_hors_test_seuils_ajustes": round(ba_ajust, 3),
            "score_moyen_par_classe_hors_test": {c: round(float(ajust.loc[ajust["groupe"] == c, f"score_{tete}"].mean()), 3)
                                                 for c in CLASSES},
            "test_ba_4_classes": round(float(balanced_accuracy_score(y, pred)), 3),
            "test_kappa_quadratique": round(float(cohen_kappa_score(y, pred, weights="quadratic")), 3),
            "test_exact_ou_a_une_classe": round(float(np.mean(np.abs(pred - y) <= 1)), 3),
            "test_matrice_confusion": confusion_matrix(y, pred, labels=range(4)).tolist(),
            "test_effectifs": {c: int((y == i).sum()) for i, c in enumerate(CLASSES)},
        }
    (RUNS / args.nom / "quatre_classes_seuils.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for tete, r in res.items():
        print(f"\n=== tête {tete} ===")
        print("score moyen par classe (hors test) :", r["score_moyen_par_classe_hors_test"])
        print("seuils :", r["seuils"], "| BA hors test (sur les sujets ayant servi à fixer les seuils) :",
              r["ba_hors_test_seuils_ajustes"])
        print(f"TEST : BA 4 classes {r['test_ba_4_classes']} (hasard 0,25) | kappa quadratique "
              f"{r['test_kappa_quadratique']} | exact ou à une classe près {r['test_exact_ou_a_une_classe']}")
        print("matrice de confusion (lignes = vrai, colonnes = prédit ; CN, sMCI, pMCI, AD) :")
        print(pd.DataFrame(r["test_matrice_confusion"], index=CLASSES, columns=CLASSES).to_string())


if __name__ == "__main__":
    main()
