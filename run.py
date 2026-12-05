"""Prédire avec un run entraîné, pour un sujet du dataset ou une IRM alignée comme celles du dataset (181×217×181, 1 mm) avec son masque.

    python run.py --nom stades --sujet 002_S_0295 [--expliquer]     # --expliquer : + PDF d'explication
    python run.py --nom cn_ad --irm irm.nii.gz --masque masque.nii.gz --age 74 --sexe 1   # sexe : 1 = homme
"""
import argparse
from pathlib import Path

from donnees import preparer_irm
from model.prediction import Predicteur, decrire

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--nom", required=True, help="dossier runs/<nom>/")
p.add_argument("--sujet", help="ex. 002_S_0295")
p.add_argument("--irm", help="IRM (NIfTI)")
p.add_argument("--masque", help="masque du cerveau")
p.add_argument("--age", type=float)
p.add_argument("--sexe", type=float)
p.add_argument("--expliquer", action="store_true", help="PDF d'explication")
args = p.parse_args()

pred = Predicteur(args.nom)
if args.sujet:
    ligne = pred.sujets.set_index("sujet").loc[args.sujet]
    volume, age, sexe, nom = pred.volume_sujet(args.sujet), ligne["age"], ligne["sexe"], args.sujet
    infos = (f"{args.sujet} : groupe {ligne['groupe']}, {age:.0f} ans, split {ligne['split']}"
             + ("" if ligne["split"] == "test" else " (a servi à l'entraînement : résultat optimiste)"))
else:
    volume, age, sexe = preparer_irm(args.irm, args.masque), args.age, args.sexe
    nom, infos = Path(args.irm).name.split(".")[0], f"IRM {args.irm}"
print(infos)

if args.expliquer:   # le PDF contient aussi la prédiction
    from explicabilite.sujet import expliquer_sujet
    expliquer_sujet(pred, volume, nom, age, sexe, infos)
else:
    res = pred.predire(volume[None], None if age is None else [age], None if sexe is None else [sexe])
    print("\n".join(decrire(res, pred.classes, pred.ordinal)))
