"""Prétraitement des IRM ADNI, étape par étape ou tout d'un coup.

    python -m preprocess                 # tout : volumes, zones, cartes, scores, mesures
    python -m preprocess cartes scores   # seulement certaines étapes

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
for etape in p.parse_args().etapes:
    print(f"== {etape}", flush=True)
    importlib.import_module(f"preprocess.{etape}").main()
