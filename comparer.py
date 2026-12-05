"""Tableau de comparaison des CNN, à partir des runs lancés par comparer_tout.sh.

    python comparer.py                # les 3 tâches
    python comparer.py CN_AD

Écrit aussi comparaison.md. Les écarts sont calculés par rapport au CNN d'origine.
"""
import json
import sys

import config as C

ARCHIS = ["origine", "resnet_bn", "resnet_gn"]
REFERENCE = "origine"


def lire(chemin):
    return json.loads(chemin.read_text()) if chemin.exists() else None


def moyenne(v):
    """Une métrique de validation est [moyenne, écart-type] ; une métrique de test est un nombre."""
    return v[0] if isinstance(v, list) else v


def fmt(v, ic=None):
    if v is None:
        return "—"
    txt = f"{v[0]:.3f} ± {v[1]:.3f}" if isinstance(v, list) else f"{v:.3f}"
    return txt + (f" [{ic[0]:.2f}, {ic[1]:.2f}]" if ic else "")


def tableau_cnn_seul(tache):
    """AUC de validation du CNN seul, pli par pli."""
    bilans = {a: lire(C.FEATURES / f"cnn_{a}_{tache}" / f"bilan_{tache}.json") or {} for a in ARCHIS}
    plis = sorted({p for b in bilans.values() for p in b})
    if not plis:
        return []
    lignes = ["CNN seul, AUC de validation par pli :", "",
              "| CNN | " + " | ".join(f"pli {p}" for p in plis) + " | moyenne |",
              "|---|" + "---|" * (len(plis) + 1)]
    for a, b in bilans.items():
        aucs = [b[p]["val_auc"] for p in plis if p in b]
        cases = [f"{b[p]['val_auc']:.3f}" if p in b else "—" for p in plis]
        moy = f"{sum(aucs) / len(aucs):.3f}" if aucs else "—"
        lignes.append(f"| {a} | " + " | ".join(cases) + f" | {moy} |")
    return lignes + [""]


def tableau_modele(tache):
    """Validation et test du modèle complet, tête sans âge/sexe."""
    sans = {a: (lire(C.RUNS / f"{a}_{tache}" / "resultats.json") or {}).get("sans", {}) for a in ARCHIS}
    parties = [p for p in ("val", "test", "mci_test") if any(p in s for s in sans.values())]
    if not parties:
        return []
    autres = [a for a in ARCHIS if a != REFERENCE]
    lignes = ["Modèle complet, tête sans âge/sexe :", "",
              "| partie | métrique | " + " | ".join(ARCHIS) + " | " +
              " | ".join(f"{a} − {REFERENCE}" for a in autres) + " |",
              "|---|---|" + "---|" * (len(ARCHIS) + len(autres))]
    for p in parties:
        metriques = []
        for s in sans.values():
            metriques += [k for k, v in s.get(p, {}).items()
                          if isinstance(v, (int, float, list)) and k not in metriques and k != "confusion"]
        for k in metriques:
            vals = {a: sans[a].get(p, {}).get(k) for a in ARCHIS}
            ics = {a: sans[a].get(p, {}).get("ic95", {}).get(k) for a in ARCHIS}
            ref = moyenne(vals[REFERENCE])
            ecarts = [f"{moyenne(vals[a]) - ref:+.3f}" if vals[a] is not None and ref is not None else "—"
                      for a in autres]
            lignes.append(f"| {p} | {k} | " + " | ".join(fmt(vals[a], ics[a]) for a in ARCHIS) + " | " +
                          " | ".join(ecarts) + " |")
    return lignes + [""]


if __name__ == "__main__":
    taches = sys.argv[1:] or ["CN_AD", "sMCI_pMCI", "ordinal"]
    texte = ["# Comparaison des CNN des zones", "",
             "Choisir sur la validation. Au test, un écart plus petit que l'intervalle de confiance "
             "ne prouve rien.", ""]
    for t in taches:
        partie = tableau_cnn_seul(t) + tableau_modele(t)
        texte += [f"## {t}", ""] + (partie or ["(pas encore de résultats)", ""])
    print("\n".join(texte))
    (C.RACINE / "comparaison.md").write_text("\n".join(texte), encoding="utf-8")
