"""Évaluer un run sur le test (à ne faire qu'une fois par modèle retenu).

    python eval.py --nom v1
    python eval.py --nom v1 v1_g1 v1_g2 --sortie v1_ens     # ensemble de plusieurs graines

Écrit runs/<nom>/resultats.md et resultats.json : validation (moyenne ± écart-type des
5 plis) et test (ensemble des 5 plis, IC 95 % par bootstrap).
"""
import argparse

from model.evaluation import evaluer

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--nom", required=True, nargs="+", help="nom du run, ou plusieurs runs à moyenner (ensemble)")
p.add_argument("--sortie", help="avec plusieurs runs : dossier runs/<sortie>/ des résultats")
args = p.parse_args()
if len(args.nom) > 1 and not args.sortie:   # sinon les résultats du 1er run seraient écrasés
    p.error("avec plusieurs runs, donner --sortie")
evaluer(args.nom, args.sortie)
