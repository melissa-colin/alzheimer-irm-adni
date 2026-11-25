"""Prétraitement des IRM ADNI, étape par étape ou tout d'un coup.

    python -m preprocess                 # tout : volumes, zones, cartes, scores, mesures
    python -m preprocess cartes scores   # seulement certaines étapes
    python -m preprocess volumes --limite 20

- volumes : IRM brutes -> data/preprocessed/volumes.npy et sujets.csv
- zones   : zones de l'atlas Harvard-Oxford -> data/zones/
- cartes  : cartes de différence entre classes (d de Cohen, train seul) -> data/cartes/
- scores  : score de pertinence 0..1 de chaque zone -> data/scores/
- mesures : intensité, LCR et part de cerveau par sujet et par zone -> data/mesures/
"""
import argparse
import importlib

ETAPES = ["volumes", "zones", "cartes", "scores", "mesures"]

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("etapes", nargs="*", choices=ETAPES, default=ETAPES)
p.add_argument("--limite", type=int, default=None, help="volumes : ne traiter que N sujets (test)")
p.add_argument("--workers", type=int, default=8, help="volumes : nombre de fils")
args = p.parse_args()
for etape in args.etapes:
    print(f"== {etape}", flush=True)
    importlib.import_module(f"preprocess.{etape}").main(args)
