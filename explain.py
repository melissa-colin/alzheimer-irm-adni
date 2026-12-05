"""Expliquer les décisions d'un run.

Pour une IRM (un sujet du dataset ou une IRM quelconque) : un PDF avec la prédiction,
l'importance de chaque zone selon 8 méthodes, les zones sur lesquelles elles s'accordent
et les cartes au voxel sur l'IRM du sujet (runs/<nom>/explications/<sujet>.pdf).

    python explain.py --nom o4_zero --sujet 002_S_0295
    python explain.py --nom v1 --irm t1.nii.gz --masque masque.nii.gz --age 74 --sexe 1

Pour tout le test (--groupe) : les mêmes méthodes plus la permutation, le consensus entre
méthodes, les masques des zones et voxels sûrs et les figures (runs/<nom>/explicabilite/).

    python explain.py --nom v1 --groupe
"""
import argparse
from pathlib import Path

import torch

from donnees import preparer_irm
from explicabilite.groupe import expliquer_groupe
from explicabilite.sujet import expliquer_sujet
from model.prediction import Predicteur

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--nom", required=True, help="nom du run (dossier runs/<nom>/)")
p.add_argument("--sujet", help="identifiant ADNI d'un sujet du dataset, ex. 002_S_0295")
p.add_argument("--irm", help="IRM T1 (NIfTI, espace MNI 1 mm)")
p.add_argument("--masque", help="masque du cerveau de l'IRM (NIfTI)")
p.add_argument("--age", type=float)
p.add_argument("--sexe", type=float, help="1 = homme, 0 = femme")
p.add_argument("--groupe", action="store_true", help="expliquer tout le test et chercher le consensus")
p.add_argument("--partie", default="test", choices=["test", "val"],
               help="--groupe : sujets expliqués (val : chaque modèle explique la validation de son pli)")
p.add_argument("--controle", type=int, default=30, help="--groupe : sujets du contrôle « modèle aléatoire »")
p.add_argument("--top", type=int, default=15, help="taille du top de chaque méthode")
p.add_argument("--seuil", type=float, default=0.75, help="part des méthodes pour qu'une zone soit sûre")
p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
args = p.parse_args()
if not args.groupe and not args.sujet and not (args.irm and args.masque):
    p.error("donner --groupe, --sujet, ou --irm et --masque")

pred = Predicteur(args.nom, args.device)
if args.groupe:
    expliquer_groupe(pred, args.controle, args.top, args.seuil, partie=args.partie)
elif args.sujet:
    ligne = pred.sujets.set_index("sujet").loc[args.sujet]
    infos = (f"groupe réel {ligne['groupe']}, {ligne['age']:.0f} ans, split {ligne['split']}"
             + ("" if ligne["split"] == "test" else " (a servi à l'entraînement : explication optimiste)"))
    expliquer_sujet(pred, pred.volume_sujet(args.sujet), args.sujet, ligne["age"], ligne["sexe"], infos,
                    args.top, args.seuil)
else:
    expliquer_sujet(pred, preparer_irm(args.irm, args.masque), Path(args.irm).name.split(".")[0], args.age,
                    args.sexe, f"IRM {args.irm}", args.top, args.seuil)
