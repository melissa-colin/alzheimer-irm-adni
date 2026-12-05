"""Le sélecteur : un MLP partagé donne à chaque zone, pour chaque patient, un poids de 0 à 1."""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import config as C

MESURES = ("intensite", "lcr", "cerveau")


def entrees_selection(mesures, zones, tache, pli, mesures_train):
    """Entrées [N, K, 7] : score, littérature, d moyen, taille, puis les 3 mesures du patient
    centrées-réduites sur le train du pli."""
    scores = pd.read_csv(C.SCORES / "zones_scores.csv").set_index("nom").loc[zones]
    taches = list(C.TACHES) if tache == "ordinal" else [tache]
    score = np.mean([scores[f"score_{t}_pli{pli}"] for t in taches], 0)
    d_moyen = np.mean([scores[f"d_moyen_{t}"] for t in taches], 0)
    statiques = np.stack([score, scores["litterature"], np.tanh(2 * d_moyen), np.log10(scores["voxels"]) - 4], 1)
    par_sujet = []
    for m in MESURES:
        colonnes = [f"{m}__{z}" for z in zones]
        x, xt = mesures[colonnes].to_numpy(np.float32), mesures_train[colonnes].to_numpy(np.float32)
        par_sujet.append((x - xt.mean(0)) / (xt.std(0) + 1e-6))   # certaines mesures sont constantes
    entrees = np.concatenate([np.broadcast_to(statiques[None], (len(x), *statiques.shape)),
                              np.stack(par_sujet, -1)], -1)
    return entrees.astype(np.float32)


class SelecteurZones(nn.Module):
    """poids = sigmoïde(a · (4 · score - 2) + MLP) ; au départ le MLP est nul, donc on garde les
    zones les mieux notées. libre : sans le terme a priori."""

    def __init__(self, libre):
        super().__init__()
        self.libre = libre
        self.mlp = nn.Sequential(nn.Linear(7, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 1))
        if not libre:
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)
        self.a = nn.Parameter(torch.ones(1))

    def forward(self, entrees):
        a_priori = 0 if self.libre else self.a * (4 * entrees[..., 0] - 2)
        return torch.sigmoid(a_priori + self.mlp(entrees).squeeze(-1))
