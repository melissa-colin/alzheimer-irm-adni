"""Explication ante hoc : ce que chaque zone dit seule (« grading » par zone).

Le CNN des zones a une tête par zone : chaque zone prédit seule la classe. Pour chaque pli,
AUC de chaque zone sur la validation du pli (jamais vue par ce CNN), puis moyenne sur les
plis. Comparaison au consensus des méthodes post hoc (Spearman, zones gardées) et aux
cartes de différence.

    python experiences/grading_zones.py v1      # écrit runs/v1/explicabilite/zones_grading.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # racine du dépôt
import config as C  # noqa: E402
from donnees import charger_features, charger_zones, cible, sujets_pli  # noqa: E402
from model.evaluation import auc  # noqa: E402

nom = sys.argv[1]
cfg = C.config_run(nom)
sujets = C.charger_sujets()
aucs = []
for pli in cfg.plis.split(","):
    etat = torch.load(C.FEATURES / cfg.cnn / f"encodeur_pli{pli}.pt", map_location="cpu")
    val = sujets_pli(sujets, cfg.tache, pli)[1]
    h = charger_features(cfg.cnn, pli)[val["index"].to_numpy()]
    score = h @ etat["tete.weight"][0].numpy() + etat["tete.bias"].item() + etat["biais_zone"].numpy()   # N×K
    aucs.append([auc(cible(val, cfg.tache), s) for s in score.T])

dos = C.RUNS / nom / "explicabilite"
g = pd.Series(np.mean(aucs, 0), index=charger_zones()[0]).sort_values(ascending=False)
g.rename("auc_val").to_csv(dos / "zones_grading.csv", index_label="zone")
consensus = pd.read_csv(dos / "consensus.csv", index_col="zone")
frequence = pd.read_csv(dos / "zones_selection_frequence.csv", index_col="zone")["importance"]
gardees = frequence.index[frequence >= 0.5]
print(f"{nom} : 10 zones qui prédisent le mieux seules (AUC de validation)")
print(g.head(10).round(3).to_string())
print(f"Spearman avec le consensus post hoc (zones gardées) : "
      f"{g[gardees].corr(-consensus.loc[gardees, 'rang_moyen'], method='spearman'):.2f} ; "
      f"avec les cartes de différence (113 zones) : {g.corr(-consensus['rang_donnees_d'], method='spearman'):.2f}")
