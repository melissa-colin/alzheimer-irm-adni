"""Ce que partagent les étapes du modèle : chemins, sujets d'un pli, métriques."""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "preprocess"))
import config as C  # noqa: E402  (chemins et constantes du prétraitement)

FEATURES = C.DATA / "features"
RUNS = C.RACINE / "runs"


def sujets_pli(sujets, tache, pli):
    """Sujets d'entraînement, de validation et de test d'une tâche pour un pli (0..4).

    Le pli k sert de validation, les quatre autres d'entraînement ; le test est le même
    pour tous les plis (colonne split de data/split/split_adni.txt).
    """
    groupes = C.TACHES[tache]
    s = sujets[sujets["groupe"].isin(groupes)]
    test = s[s["split"] == "test"]
    hors_test = s[s["split"] != "test"]
    val = hors_test[hors_test["pli"].astype(str) == str(pli)]
    train = hors_test[hors_test["pli"].astype(str) != str(pli)]
    return train, val, test


CLASSES_ORDINALES = ["CN", "sMCI", "pMCI", "AD"]


def sujets_pli_ordinal(sujets, pli):
    """Comme sujets_pli, mais pour les 4 classes ordonnées CN < sMCI < pMCI < AD."""
    s = sujets[sujets["groupe"].isin(CLASSES_ORDINALES)]
    test = s[s["split"] == "test"]
    hors_test = s[s["split"] != "test"]
    return (hors_test[hors_test["pli"].astype(str) != str(pli)],
            hors_test[hors_test["pli"].astype(str) == str(pli)], test)


def rang(df):
    """Classe ordinale 0..3 (CN, sMCI, pMCI, AD)."""
    return df["groupe"].map({c: i for i, c in enumerate(CLASSES_ORDINALES)}).to_numpy()


def cible(df, tache):
    """1 pour la seconde classe de la tâche (AD ou pMCI), 0 pour la première."""
    return (df["groupe"] == C.TACHES[tache][1]).to_numpy().astype(np.float32)


def metriques(y, p, seuil=0.5):
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= seuil).astype(int)
    return {"ba": float(balanced_accuracy_score(y, pred)),
            "auc": float(roc_auc_score(y, p)) if len(set(y)) == 2 else float("nan"),
            "sens": float((pred[y == 1] == 1).mean()), "spec": float((pred[y == 0] == 0).mean())}
