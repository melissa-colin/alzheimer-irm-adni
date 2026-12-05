"""Prédire avec un run entraîné, pour un sujet du dataset ou pour une IRM quelconque.

    python run.py --nom o4_zero --sujet 002_S_0295
    python run.py --nom o4_zero --sujet 002_S_0295 --expliquer     # + PDF d'explication
    python run.py --nom v1 --irm t1.nii.gz --masque masque.nii.gz --age 74 --sexe 1

L'IRM doit être une T1 dans l'espace MNI 1 mm (181×217×181), comme les IRM ADNI fournies,
avec le masque du cerveau. --sexe : 1 = homme, 0 = femme (codage du CSV ADNI).
Sans âge ni sexe, seule la tête « image seule » a du sens.

--expliquer : en plus de la prédiction, un PDF avec l'importance de chaque zone selon 8
méthodes, les zones sur lesquelles elles s'accordent et les cartes au voxel sur l'IRM du
sujet (runs/<nom>/explications/<sujet>.pdf). Compter environ 40 s sur GPU.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from donnees import preparer_irm
from model.prediction import Predicteur, decrire

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--nom", required=True, help="nom du run (dossier runs/<nom>/)")
p.add_argument("--sujet", help="identifiant ADNI d'un sujet du dataset, ex. 002_S_0295")
p.add_argument("--irm", help="IRM T1 (NIfTI)")
p.add_argument("--masque", help="masque du cerveau de l'IRM (NIfTI)")
p.add_argument("--age", type=float)
p.add_argument("--sexe", type=float)
p.add_argument("--expliquer", action="store_true", help="écrire aussi le PDF d'explication")
p.add_argument("--json", help="enregistrer la prédiction dans ce fichier")
p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
args = p.parse_args()

pred = Predicteur(args.nom, args.device)
if args.sujet:
    ligne = pred.sujets.set_index("sujet").loc[args.sujet]
    volume, age, sexe, nom = pred.volume_sujet(args.sujet), ligne["age"], ligne["sexe"], args.sujet
    infos = (f"{args.sujet} : groupe {ligne['groupe']}, {age:.0f} ans, split {ligne['split']}"
             + ("" if ligne["split"] == "test" else " (a servi à l'entraînement : résultat optimiste)"))
else:
    volume, age, sexe = preparer_irm(args.irm, args.masque), args.age, args.sexe
    nom, infos = Path(args.irm).name.split(".")[0], f"IRM {args.irm}"
print(infos)

if args.expliquer:   # le PDF contient aussi la prédiction (captum n'est importé que dans ce cas)
    from explicabilite.sujet import expliquer_sujet
    expliquer_sujet(pred, volume, nom, age, sexe, infos)
else:
    res = pred.predire(volume[None], None if age is None else [age], None if sexe is None else [sexe])
    print("\n".join(decrire(res, pred.classes, pred.ordinal)))
    if args.json:
        with open(args.json, "w") as f:
            json.dump({t: {k: np.asarray(v)[0].tolist() for k, v in r.items()} for t, r in res.items()}, f, indent=1)
