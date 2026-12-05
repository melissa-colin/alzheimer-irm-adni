"""Le sélecteur : un MLP qui donne à chaque zone, pour chaque patient, un poids de 0 à 1.

Entrées du MLP pour un couple (sujet, zone), toutes calculées sans voir le test :
- ce qui vient de l'atlas et des cartes de différence (le même pour tous les patients) :
  score de pertinence de la zone pour la tâche dans ce pli, score littérature, d moyen
  (sens de l'effet), taille de la zone (log) ;
- ce qui est propre au patient : intensité moyenne, part de LCR et part de cerveau dans la
  zone (data/mesures/mesures_zones.csv), centrées-réduites zone par zone sur le train du pli.
Le MLP est partagé par toutes les zones ; il apprend avec le reste du modèle.

Le poids sert deux fois dans le transformer : on garde les k zones de plus fort poids de chaque
patient, et leurs vecteurs sont multipliés par ce poids (ce qui laisse passer le gradient).
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import config as C

MESURES = ("intensite", "lcr", "cerveau")


def entrees_selection(mesures, zones, tache, pli, mesures_train):
    """Tableau [N, K, 7] des entrées du sélecteur pour N sujets.

    mesures : table N × (mesure__zone) des sujets (data/mesures/mesures_zones.csv ou
    donnees.mesures_zones) ; mesures_train : la même table pour le train du pli, qui sert à
    centrer-réduire. pli : « 0 » à « 4 » ou « tous » ; tache : « CN_AD », « sMCI_pMCI » ou
    « ordinal » (moyenne des scores des deux tâches).
    """
    scores = pd.read_csv(C.SCORES / "zones_scores.csv").set_index("nom").loc[zones]
    taches = list(C.TACHES) if tache == "ordinal" else [tache]
    score = np.mean([scores[f"score_{t}_pli{pli}"] for t in taches], 0)
    d_moyen = np.mean([scores[f"d_moyen_{t}"] for t in taches], 0)
    statiques = np.stack([score, scores["litterature"], np.tanh(2 * d_moyen), np.log10(scores["voxels"]) - 4], 1)
    par_sujet = []
    for m in MESURES:
        colonnes = [f"{m}__{z}" for z in zones]
        x, xt = mesures[colonnes].to_numpy(np.float32), mesures_train[colonnes].to_numpy(np.float32)
        par_sujet.append((x - xt.mean(0)) / (xt.std(0) + 1e-6))
    entrees = np.concatenate([np.broadcast_to(statiques[None], (len(x), *statiques.shape)),
                              np.stack(par_sujet, -1)], -1)
    return entrees.astype(np.float32)


class SelecteurZones(nn.Module):
    """MLP partagé : 7 descripteurs d'une zone pour un patient -> poids dans ]0, 1[.

    poids = sigmoïde(a · (4 · score - 2) + MLP(descripteurs)). Au départ (MLP nul, a = 1),
    le poids ne dépend que du score de pertinence : on garde les zones les mieux notées par
    les cartes de différence. L'entraînement apprend ensuite à corriger ce choix selon le
    patient (mesures) et à doser la confiance dans le score (a).

    libre=True : pas de terme a priori, poids = sigmoïde(MLP(descripteurs)) avec un MLP
    initialisé au hasard ; le MLP voit les mêmes descripteurs mais doit tout apprendre.
    """

    def __init__(self, n_entrees=7, cache=32, libre=False):
        super().__init__()
        self.libre = libre
        self.mlp = nn.Sequential(nn.Linear(n_entrees, cache), nn.GELU(), nn.Linear(cache, cache), nn.GELU(),
                                 nn.Linear(cache, 1))
        if not libre:
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)
        self.a = nn.Parameter(torch.ones(1))

    def forward(self, entrees):
        """entrees : B×K×7 (la colonne 0 est le score de pertinence) -> poids B×K."""
        a_priori = 0 if self.libre else self.a * (4 * entrees[..., 0] - 2)
        return torch.sigmoid(a_priori + self.mlp(entrees).squeeze(-1))
