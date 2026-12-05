"""Évaluer un run sur le test (à ne faire qu'une fois par modèle retenu).

    python eval.py --nom v1
    python eval.py --nom v1 v1_g1 v1_g2 --sortie v1_ens     # ensemble de plusieurs graines
    python eval.py --nom v1 --expliquer                     # + explicabilité sur tout le test
    python eval.py --nom v1 --expliquer val                 # explicabilité sur la validation

Écrit runs/<nom>/resultats.md et resultats.json : validation (moyenne ± écart-type des
5 plis) et test (ensemble des 5 plis, IC 95 % par bootstrap).

--expliquer : toutes les méthodes d'explicabilité sur les sujets du test (ou, avec « val »,
chaque modèle sur la validation de son pli), le consensus entre méthodes, les masques des
zones et des voxels sûrs et les figures (runs/<nom>/explicabilite/ ou explicabilite_val/).
Compter 15 à 30 min sur GPU.
"""
import argparse

import torch

from model.evaluation import evaluer

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--nom", required=True, nargs="+", help="nom du run, ou plusieurs runs à moyenner (ensemble)")
p.add_argument("--sortie", help="avec plusieurs runs : dossier runs/<sortie>/ des résultats")
p.add_argument("--expliquer", nargs="?", const="test", choices=["test", "val"],
               help="explicabilité de groupe sur le test (défaut) ou sur la validation")
p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
args = p.parse_args()

evaluer(args.nom, args.sortie)
if args.expliquer:   # captum n'est importé que dans ce cas
    from explicabilite.groupe import expliquer_groupe
    from model.prediction import Predicteur
    expliquer_groupe(Predicteur(args.nom[0], args.device), partie=args.expliquer)
