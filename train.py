"""Entraîner un modèle : CNN des zones puis sélecteur + transformer + deux têtes, sur les 5 plis.

    python train.py --nom v1 --tache CN_AD --cnn notre_cnn --archi origine        # modèles retenus : CNN origine
    python train.py --nom o4_zero --tache ordinal --cnn cnn_ord --archi origine
    python train.py --nom essai --tache CN_AD --cnn notre_cnn --sans-cnn   # réutilise un CNN déjà entraîné
    python train.py --nom origine_CN_AD --tache CN_AD --cnn cnn_origine_CN_AD --archi origine

Le CNN va dans data/features/<cnn>/ (poids et vecteurs des zones), le modèle dans runs/<nom>/.
Ensuite : python eval.py --nom <nom>
"""
import argparse

import torch

from model import cnn, entrainement
from config import CLASSES

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--nom", required=True, help="nom du run (dossier runs/<nom>/)")
p.add_argument("--tache", default="CN_AD", choices=list(CLASSES))
p.add_argument("--cnn", default="notre_cnn", help="nom du CNN des zones (dossier data/features/<cnn>/)")
p.add_argument("--sans-cnn", action="store_true", help="ne pas réentraîner le CNN, utiliser ses vecteurs")
p.add_argument("--plis", default="0,1,2,3,4")
p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
p.add_argument("--graine", type=int, default=42)
g = p.add_argument_group("CNN des zones")
g.add_argument("--archi", default="resnet_bn", choices=["origine", "resnet_bn", "resnet_gn"],
               help="CNN des zones (voir model/cnn.py)")
g.add_argument("--epoques-cnn", type=int, default=60)
g.add_argument("--patience-cnn", type=int, default=15)
g.add_argument("--batch-cnn", type=int, default=4)
g.add_argument("--lr-cnn", type=float, default=3e-4)
g = p.add_argument_group("sélecteur + transformer + têtes")
g.add_argument("--k", type=int, default=24, help="zones gardées par patient")
g.add_argument("--d", type=int, default=128)
g.add_argument("--couches", type=int, default=2)
g.add_argument("--tetes", type=int, default=4)
g.add_argument("--dropout", type=float, default=0.3)
g.add_argument("--bruit", type=float, default=0.1)
g.add_argument("--lr", type=float, default=3e-4)
g.add_argument("--wd", type=float, default=1e-2)
g.add_argument("--batch", type=int, default=32)
g.add_argument("--epoques", type=int, default=300)
g.add_argument("--patience", type=int, default=40)
g.add_argument("--score", default="donnees", choices=["donnees", "grading"],
               help="score de pertinence des zones pour le sélecteur : cartes de différence, ou AUC de chaque "
                    "zone seule d'après le CNN (train du pli)")
g.add_argument("--selecteur", default="apriori", choices=["apriori", "libre"],
               help="apriori : poids initialisé par le score de pertinence ; libre : MLP seul, sans a priori")
g.add_argument("--exclure", default=None, help="zones interdites au modèle, séparées par des virgules (test fort)")
args = p.parse_args()

if not args.sans_cnn:
    cnn.entrainer(args)
entrainement.entrainer(args)
print(f"\nfini ; évaluer sur le test : python eval.py --nom {args.nom}")
