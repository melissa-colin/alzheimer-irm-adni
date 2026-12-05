"""Explication ante hoc : ce que chaque zone dit seule (« grading » par zone).

Le CNN des zones a une tête par zone (Coupé 2012, Nguyen 2021) : chaque zone prédit seule la
classe. Pour chaque pli, on calcule l'AUC de chaque zone sur la validation du pli (jamais
vue par ce CNN), puis la moyenne sur les plis. Comparaison au consensus des méthodes post
hoc : corrélation de Spearman sur les zones gardées par le sélecteur.

    python experiences/grading_zones.py v1          # écrit runs/v1/explicabilite/zones_grading.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # racine du dépôt
import config as C  # noqa: E402
from donnees import charger_features, charger_zones, cible, sujets_pli  # noqa: E402

nom = sys.argv[1]
cfg = json.loads((C.RUNS / nom / "config.json").read_text())
sujets, zones = C.charger_sujets(), charger_zones()[0]
auc = []
for pli in cfg["plis"].split(","):
    etat = torch.load(C.FEATURES / cfg["cnn"] / f"encodeur_pli{pli}.pt", map_location="cpu")
    val = sujets_pli(sujets, cfg["tache"], pli)[1]
    h = charger_features(cfg["cnn"], pli, sujets)[val["index"].to_numpy()]          # N×K×128
    score = h @ etat["tete.weight"][0].numpy() + etat["tete.bias"].item() + etat["biais_zone"].numpy()   # N×K
    y = cible(val, cfg["tache"])
    if cfg["tache"] == "ordinal":   # gravité de la zone : AUC CN/AD et sMCI/pMCI, moyennées
        cnad, mci = np.isin(y, [0, 3]), np.isin(y, [1, 2])
        auc.append([(roc_auc_score(y[cnad] == 3, s[cnad]) + roc_auc_score(y[mci] == 2, s[mci])) / 2
                    for s in score.T])
    else:
        auc.append([roc_auc_score(y, s) for s in score.T])
auc = np.mean(auc, 0)
dos = C.RUNS / nom / "explicabilite"
df = pd.DataFrame({"zone": zones, "auc_val": auc}).sort_values("auc_val", ascending=False)
df.to_csv(dos / "zones_grading.csv", index=False)
consensus = pd.read_csv(dos / "consensus.csv", index_col="zone")
frequence = pd.read_csv(dos / "zones_selection_frequence.csv", index_col="zone")["importance"]
gardees = frequence.index[frequence >= 0.5]
g = df.set_index("zone")["auc_val"]
rho = pd.Series(g[gardees]).corr(-consensus.loc[gardees, "rang_moyen"], method="spearman")
rho_d = pd.Series(g).corr(-consensus["rang_donnees_d"], method="spearman")
print(f"{nom} : 10 zones qui prédisent le mieux seules (AUC de validation) :")
print(df.head(10).to_string(index=False))
print(f"Spearman grading / consensus post hoc (zones gardées) : {rho:.2f} ; grading / données (113 zones) : {rho_d:.2f}")
