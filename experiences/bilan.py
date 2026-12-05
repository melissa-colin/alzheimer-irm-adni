"""Tableau des expériences (runs/*/resultats.json) -> experiences/bilan.md.

Chaque ligne : moyenne ± écart-type des runs finis (graines différentes) ; le nombre de runs
est entre parenthèses. Les runs sont ceux de experiences/README.md.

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
    """Métriques principales d'un run (validation et test), None s'il n'est pas fini."""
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
    """lignes : [(nom de la ligne, [runs])]."""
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


def graines(base, premier=None):
    """Un modèle sur 5 graines de têtes, puis l'ensemble des 5."""
    return [(f"{base} : graines", [premier or f"{base}_g42"] + [f"{base}_g{g}" for g in GRAINES]),
            (f"{base} : ensemble", [f"{base}_ens5"])]


texte = ["# Expériences", ""]
for tete in ["sans", "avec"]:
    texte += tableau("CN/AD", graines("v1", "v1") + graines("rn") + graines("v1_grading") + graines("v1_libre"), tete)
    texte += tableau("4 classes", graines("o4", "o4_zero") + graines("o5") + graines("o4_grading")
                     + graines("o4_libre"), tete)
texte += tableau("CN/AD : variance du CNN (une ligne par CNN, 5 graines de têtes)",
                 [("origine, CNN de v1", ["v1"] + [f"v1_g{g}" for g in GRAINES])]
                 + [(f"{a}, graine CNN {s}", [f"cg_{a}_s{s}"] + [f"cg_{a}_s{s}_g{g}" for g in GRAINES])
                    for a in ("origine", "resnet_bn") for s in (1, 2)]
                 + [("resnet_bn, CNN de rn", [f"rn_g{g}" for g in (42, *GRAINES)])])
for ref, premier in [("v1", "v1"), ("o4_zero", "o4_zero")]:
    cas = ["sures", "hasard0", "hasard1", "hasard2"]
    texte += tableau(f"Test fort `{ref}`, zones sûres trouvées sur le test (une graine)",
                     [("référence", [premier])] + [(f"sans {c}", [f"{ref}_sans_{c}"]) for c in cas])
    texte += tableau(f"Test fort `{ref}`, zones sûres trouvées sur la validation (3 graines)",
                     [("référence", [premier, f"{ref[:2]}_g1", f"{ref[:2]}_g2"])]
                     + [(f"sans {c}", [f"{ref}_val_sans_{c}_g{g}" for g in (42, 1, 2)]) for c in cas])
(Path(__file__).parent / "bilan.md").write_text("\n".join(texte) + "\n")
print("\n".join(texte))
