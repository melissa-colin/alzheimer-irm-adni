"""Entraîner un modèle (CNN des zones puis sélecteur + transformer + têtes) sur les 5 plis.

    python train.py --nom cn_ad --tache CN_AD          # modèle CN/AD -> runs/cn_ad/, CNN dans data/features/cn_ad/
    python train.py --nom stades --tache ordinal       # modèle 4 stades (CN < sMCI < pMCI < AD)
    python train.py --nom experiences/cn_ad_graine1 --cnn cn_ad --sans-cnn --graine 1
"""
import argparse

from config import CLASSES
from model import cnn, entrainement

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--nom", required=True, help="dossier runs/<nom>/")
p.add_argument("--tache", default="CN_AD", choices=list(CLASSES))
p.add_argument("--cnn", help="dossier data/features/<cnn>/ (par défaut, le nom du run)")
p.add_argument("--sans-cnn", action="store_true", help="garder le CNN déjà entraîné")
p.add_argument("--graine", type=int, default=42)
p.add_argument("--k", type=int, default=24, help="nombre de zones gardées par patient")
p.add_argument("--archi", default="origine", choices=["origine", "resnet_bn"], help="CNN des zones")
p.add_argument("--score", default="donnees", choices=["donnees", "grading"],
               help="score des zones : cartes de différence ou AUC de chaque zone (CNN)")
p.add_argument("--selecteur", default="apriori", choices=["apriori", "libre"],
               help="libre : sélecteur sans a priori")
p.add_argument("--exclure", default="", help="zones interdites, séparées par des virgules")
p.add_argument("--ablation", default="", choices=["", "sans_transformer", "toutes_zones"],
               help="sans_transformer : moyenne des tokens ; toutes_zones : pas de top-k, les 113 zones")
p.add_argument("--bout-en-bout", default="", choices=["", "ajuste", "zero"],
               help="CNN entraîné avec le reste : ajusté depuis --cnn, ou depuis zéro")
args = p.parse_args()
args.cnn = args.cnn or args.nom

if not args.sans_cnn and not args.bout_en_bout:
    cnn.entrainer(args)
entrainement.entrainer(args)
print(f"\nfini ; évaluer sur le test : python eval.py --nom {args.nom}")
