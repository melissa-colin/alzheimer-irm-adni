"""Tableau des expériences (moyenne ± écart-type sur les graines) -> experiences/bilan.md.

    python experiences/bilan.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # racine du dépôt
import config as C  # noqa: E402

GRAINES = (1, 2, 3, 4)


def metriques(nom, tete):
    f = C.RUNS / nom / "resultats.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text())[tete]
    v, t = r["val"], r["test"]
    if "ba4" in v:
        return {"val BA4": v["ba4"][0], "val kappa": v["kappa"][0], "test BA4": t["ba4"], "test kappa": t["kappa"],
                "test AUC CN/AD": t["auc_CN_AD"], "test AUC sMCI/pMCI": t["auc_sMCI_pMCI"]}
    return {"val BA": v["ba"][0], "val AUC": v["auc"][0], "test BA": t["ba"], "test AUC": t["auc"],
            "test AUC MCI": r["mci_test"]["auc"]}


def tableau(titre, lignes, tete="sans"):
    out = [f"## {titre} (tête {tete} âge/sexe)", ""]
    for nom, runs in lignes:
        m = [x for x in (metriques(r, tete) for r in runs) if x]
        if not m:
            continue
        if len(out) == 2:
            out += ["| | " + " | ".join(m[0]) + " |", "|---" * (len(m[0]) + 1) + "|"]
        cases = [f"{np.mean([x[k] for x in m]):.3f}" + (f" ± {np.std([x[k] for x in m]):.3f}" if len(m) > 1 else "")
                 for k in m[0]]
        out.append(f"| {nom} ({len(m)}) | " + " | ".join(cases) + " |")
    return out + [""]


def graines(nom):
    """Un modèle (graine 42) et ses 4 autres graines de têtes, puis l'ensemble des 5."""
    return [(f"{nom} : graines", [nom] + [f"{nom}_graine{g}" for g in GRAINES]), (f"{nom} : ensemble", [f"{nom}_ensemble"])]


X = "experiences/"   # les runs des expériences sont dans runs/experiences/
texte = ["# Expériences", ""]
for tete in ["sans", "avec"]:
    for tache in ["cn_ad", "stades"]:
        lignes = [(f"{tache} : graines", [tache] + [X + f"{tache}_graine{g}" for g in GRAINES]),
                  (f"{tache} : ensemble", [f"{tache}_ensemble"])]
        for variante in ["resnet", "grading", "libre"]:
            lignes += graines(X + f"{tache}_{variante}")
        texte += tableau("CN/AD" if tache == "cn_ad" else "4 stades", lignes, tete)
texte += tableau("CN/AD : variance du CNN (une ligne par CNN, 5 graines de têtes)",
                 [(f"{cnn}", [X + cnn if cnn != "cn_ad" else cnn] + [X + f"{cnn}_graine{g}" for g in GRAINES])
                  for cnn in ["cn_ad", "cn_ad_cnn2", "cn_ad_cnn3", "cn_ad_resnet", "cn_ad_resnet_cnn2",
                              "cn_ad_resnet_cnn3"]])
for tache in ["cn_ad", "stades"]:
    cas = ["sures", "hasard0", "hasard1", "hasard2"]
    texte += tableau(f"Test fort {tache}, zones sûres trouvées sur le test (une graine)",
                     [("référence", [tache])] + [(f"sans {c}", [X + f"{tache}_sans_{c}"]) for c in cas])
    texte += tableau(f"Test fort {tache}, zones sûres trouvées sur la validation (3 graines)",
                     [("référence", [tache, X + f"{tache}_graine1", X + f"{tache}_graine2"])]
                     + [(f"sans {c}", [X + f"{tache}_sans_{c}_val"] + [X + f"{tache}_sans_{c}_val_graine{g}" for g in (1, 2)])
                        for c in cas])
(Path(__file__).parent / "bilan.md").write_text("\n".join(texte) + "\n")
print("\n".join(texte))
