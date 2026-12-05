"""Prétraitement des IRM : volumes, zones, cartes, scores, mesures (voir preprocess/README.md).

    python -m preprocess                 # tout
    python -m preprocess cartes scores   # certaines étapes
"""
import argparse
import importlib

ETAPES = ["volumes", "zones", "cartes", "scores", "mesures"]

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("etapes", nargs="*", choices=ETAPES, default=ETAPES)
for etape in p.parse_args().etapes:
    print(f"== {etape}", flush=True)
    importlib.import_module(f"preprocess.{etape}").main()
