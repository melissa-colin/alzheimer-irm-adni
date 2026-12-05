"""Évaluer un run sur le test (une seule fois par modèle retenu), et l'expliquer.

    python eval.py --nom cn_ad
    python eval.py --nom cn_ad experiences/cn_ad_graine1 experiences/cn_ad_graine2 --sortie cn_ad_ensemble
    python eval.py --nom cn_ad --expliquer [val]     # + explicabilité sur le test (ou la validation)
"""
import argparse

from model.evaluation import evaluer

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--nom", required=True, nargs="+", help="un run, ou plusieurs (ensemble)")
p.add_argument("--sortie", help="dossier de l'ensemble")
p.add_argument("--expliquer", nargs="?", const="test", choices=["test", "val"],
               help="test (défaut) ou val")
args = p.parse_args()

evaluer(args.nom, args.sortie)
if args.expliquer:
    from explicabilite.groupe import expliquer_groupe
    from model.prediction import Predicteur
    expliquer_groupe(Predicteur(args.nom[0]), partie=args.expliquer)
