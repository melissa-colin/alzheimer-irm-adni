"""Évaluer un run sur le test (à ne faire qu'une fois par modèle retenu).

    python eval.py --nom v1

Écrit runs/<nom>/resultats.md et resultats.json : validation (moyenne ± écart-type des
5 plis) et test (ensemble des 5 plis, IC 95 % par bootstrap).
"""
import argparse

from model.evaluation import evaluer

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--nom", required=True, help="nom du run (dossier runs/<nom>/)")
evaluer(p.parse_args().nom)
