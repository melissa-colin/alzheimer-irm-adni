"""Tableau récapitulatif des expériences complémentaires (runs/*/resultats.json) -> experiences/bilan.md.

Pour chaque groupe de runs : validation (moyenne des 5 plis) et test, tête sans âge/sexe et
tête avec. Les graines donnent moyenne ± écart-type ; l'ensemble est évalué à part.

    python experiences/bilan.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # racine du dépôt
import config as C  # noqa: E402

GROUPES = {
    "CN/AD : graines du modèle v1": (["v1", "v1_g1", "v1_g2", "v1_g3", "v1_g4"], "v1_ens5"),
    "CN/AD : CNN resnet_bn de la PR (poids reçus), mêmes têtes": ([f"rn_g{g}" for g in (42, 1, 2, 3, 4)], "rn_ens5"),
    "CN/AD : sélecteur guidé par le grading": ([f"v1_grading_g{g}" for g in (42, 1, 2, 3, 4)], "v1_grading_ens5"),
    "4 classes : graines du modèle o4_zero": (["o4_zero", "o4_g1", "o4_g2", "o4_g3", "o4_g4"], "o4_ens5"),
    "4 classes : sélecteur guidé par le grading": ([f"o4_grading_g{g}" for g in (42, 1, 2, 3, 4)], "o4_grading_ens5"),
}
TEST_FORT = {"v1": ["v1_sans_sures", "v1_sans_hasard0", "v1_sans_hasard1", "v1_sans_hasard2"],
             "o4_zero": ["o4_zero_sans_sures", "o4_zero_sans_hasard0", "o4_zero_sans_hasard1", "o4_zero_sans_hasard2"]}


def lire(nom):
    f = C.RUNS / nom / "resultats.json"
    return json.loads(f.read_text()) if f.exists() else None


def metriques(r, tete):
    """(métriques de validation, métriques de test) d'une tête, selon la tâche."""
    v, t = r[tete]["val"], r[tete]["test"]
    if "ba4" in v:
        return ({"BA4": v["ba4"][0], "kappa": v["kappa"][0]},
                {"BA4": t["ba4"], "kappa": t["kappa"], "AUC CN/AD": t["auc_CN_AD"], "AUC sMCI/pMCI": t["auc_sMCI_pMCI"]})
    mci = r[tete].get("mci_test", {}).get("auc")
    return {"BA": v["ba"][0], "AUC": v["auc"][0]}, {"BA": t["ba"], "AUC": t["auc"], "AUC MCI": mci}


def ligne(titre, valeurs):
    return f"| {titre} | " + " | ".join(valeurs) + " |"


texte = ["# Expériences complémentaires", ""]
for titre, (noms, ens) in GROUPES.items():
    runs = [r for r in map(lire, noms) if r]
    if not runs:
        continue
    texte += [f"## {titre} ({len(runs)} graines)", ""]
    for tete in ["sans", "avec"]:
        val = [metriques(r, tete)[0] for r in runs]
        test = [metriques(r, tete)[1] for r in runs]
        cles_v, cles_t = list(val[0]), list(test[0])
        texte += [f"Tête {tete} âge/sexe :", "",
                  ligne("", [f"val {k}" for k in cles_v] + [f"test {k}" for k in cles_t]),
                  "|---|" + "---|" * (len(cles_v) + len(cles_t)),
                  ligne("graines : moyenne ± é.-t.",
                        [f"{np.mean([x[k] for x in val]):.3f} ± {np.std([x[k] for x in val]):.3f}" for k in cles_v] +
                        [f"{np.mean([x[k] for x in test]):.3f} ± {np.std([x[k] for x in test]):.3f}" for k in cles_t])]
        r = lire(ens)
        if r:
            v, t = metriques(r, tete)
            texte.append(ligne("ensemble des graines", [f"{v[k]:.3f}" for k in cles_v] + [f"{t[k]:.3f}" for k in cles_t]))
        texte.append("")

texte += ["## Test fort : réentraîner sans les zones sûres (tête sans âge/sexe)", ""]
for ref, noms in TEST_FORT.items():
    r0 = lire(ref)
    runs = {n: lire(n) for n in noms}
    if not r0 or not all(runs.values()):
        continue
    v0, t0 = metriques(r0, "sans")
    texte += [f"Référence `{ref}` : " + ", ".join(f"val {k} {x:.3f}" for k, x in v0.items()) + " ; "
              + ", ".join(f"test {k} {x:.3f}" for k, x in t0.items() if x is not None), "",
              ligne("run", [f"val {k}" for k in v0] + [f"test {k}" for k in t0]),
              "|---|" + "---|" * (len(v0) + len(t0))]
    for n, r in runs.items():
        v, t = metriques(r, "sans")
        texte.append(ligne(n, [f"{v[k]:.3f} ({v[k] - v0[k]:+.3f})" for k in v0] +
                           [f"{t[k]:.3f} ({t[k] - t0[k]:+.3f})" if t[k] is not None else "—" for k in t0]))
    texte.append("")
(Path(__file__).parent / "bilan.md").write_text("\n".join(texte) + "\n")
print("\n".join(texte))
