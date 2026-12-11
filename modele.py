"""Le modèle : sélecteur de zones, CNN 3D des zones, transformer et deux têtes (sans / avec âge et sexe)."""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C
from donnees import charger_zones

D = 128


class Seuils(nn.Module):
    """Trois seuils ordonnés b1 < b2 < b3 (tête ordinale de type CORAL)."""

    def __init__(self):
        super().__init__()
        self.b1 = nn.Parameter(torch.tensor(-1.0))
        self.ecarts = nn.Parameter(torch.ones(2))

    def forward(self):
        return torch.cat([self.b1[None], self.b1 + torch.cumsum(F.softplus(self.ecarts), 0)])


def bloc(c_in, c_out):
    return nn.Sequential(nn.Conv3d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm3d(c_out),
                         nn.LeakyReLU(0.1, True),
                         nn.Conv3d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm3d(c_out),
                         nn.LeakyReLU(0.1, True))


class BlocResiduel(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.branche = nn.Sequential(nn.Conv3d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm3d(c_out),
                                     nn.LeakyReLU(0.1, True),
                                     nn.Conv3d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm3d(c_out))
        nn.init.zeros_(self.branche[-1].weight)
        self.raccourci = nn.Sequential(nn.Conv3d(c_in, c_out, 1, bias=False), nn.BatchNorm3d(c_out))

    def forward(self, x):
        return F.leaky_relu(self.branche(x) + self.raccourci(x), 0.1)


class Encodeur(nn.Module):
    """CNN partagé : un cube de zone -> un vecteur de 128. La tête par zone sert au pré-entraînement."""

    def __init__(self, ordinal):
        super().__init__()
        noms = charger_zones()[0]
        self.tete = nn.Linear(D, 1)
        self.biais_zone = nn.Parameter(torch.zeros(len(noms)))
        self.seuils = Seuils() if ordinal else None
        self.register_buffer("droite", torch.tensor([n.endswith("_D") for n in noms]), False)
        self.cnn = nn.Sequential(bloc(3, 16), nn.MaxPool3d(2), BlocResiduel(16, 32), nn.MaxPool3d(2),
                                 BlocResiduel(32, 64), nn.MaxPool3d(2), BlocResiduel(64, 128))
        self.projection = nn.Linear(256, D)

    def vecteurs(self, x, zones=None):
        droite = self.droite if zones is None else self.droite[zones]
        x = x.clone()
        x[:, droite] = x[:, droite].flip(3)   # zones droites en miroir
        h = self.cnn(x.flatten(0, 1))
        h = torch.cat([h.mean((2, 3, 4)), h.amax((2, 3, 4))], 1)
        return self.projection(h).view(*x.shape[:2], -1)

    def forward(self, x):
        h = self.vecteurs(x)
        return h, self.tete(h).squeeze(-1) + self.biais_zone

    def proba(self, logits):
        """Moyenne des prédictions des zones (P(classe > j) en ordinal)."""
        if self.seuils is None:
            return torch.sigmoid(logits).mean(1)
        return torch.sigmoid(logits[..., None] - self.seuils()).mean(1)


class Selecteur(nn.Module):
    """poids = sigmoïde(a (4 c - 2) + MLP(entrées)) ; au départ le MLP vaut 0 et on garde les zones les mieux notées.
    libre (ablation) : sans le terme a priori, MLP initialisé au hasard."""

    def __init__(self, libre=False):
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


class Transformer(nn.Module):
    """Un token par zone gardée (vecteur × poids + embedding de la zone), un token CLS, 2 couches.
    couches = 0 (ablation) : moyenne des tokens des zones gardées."""

    def __init__(self, k, dropout, n_zones=113, couches=2):
        super().__init__()
        self.k = k
        self.proj = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D))
        self.emb_zone = nn.Embedding(n_zones, D)
        self.cls = nn.Parameter(torch.zeros(1, 1, D))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.emb_zone.weight, std=0.02)
        self.couches = nn.ModuleList([nn.TransformerEncoderLayer(D, 4, 4 * D, dropout, activation="gelu",
                                                                 batch_first=True, norm_first=True) for _ in range(couches)])
        self.norme = nn.LayerNorm(D)

    def tokens(self, feats, poids):
        garder = poids.topk(self.k, dim=1).indices
        f = torch.gather(feats, 1, garder[..., None].expand(-1, -1, feats.shape[-1]))
        w = torch.gather(poids, 1, garder)[..., None]
        return torch.cat([self.cls.expand(len(f), -1, -1), self.proj(f) * w + self.emb_zone(garder)], 1), garder

    def forward(self, feats, poids):
        x, _ = self.tokens(feats, poids)
        if not self.couches:
            return self.norme(x[:, 1:].mean(1))
        for couche in self.couches:
            x = couche(x)
        return self.norme(x[:, 0])


class Tete(nn.Module):
    """softmax (ablation) : 4 sorties de classe au lieu d'un score et trois seuils."""

    def __init__(self, d_entree, dropout, ordinal, softmax=False):
        super().__init__()
        self.score = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_entree, 64), nn.GELU(), nn.Dropout(dropout),
                                   nn.Linear(64, 4 if softmax else 1))
        self.seuils = Seuils() if ordinal and not softmax else None
        self.softmax = softmax

    def forward(self, x):
        s = self.score(x)
        if self.softmax:
            return s
        return s.squeeze(-1) if self.seuils is None else s - self.seuils()


def cumul_softmax(logits):
    """Logits des probabilités « classe > j » tirées d'une sortie softmax à 4 classes."""
    p = 1 - torch.softmax(logits.float(), -1).cumsum(-1)[..., :3]
    return torch.logit(p.clamp(1e-6, 1 - 1e-6))


class Modele(nn.Module):
    """variante (ablation) : "libre" (sélecteur sans a priori), "sans_transformer", "softmax" (tête à 4 classes)
    "fixe" (les mêmes k zones pour tous, les mieux notées par les cartes) ou "sans_litterature" (score littérature
    mis à 0) ; exclure : zones jamais gardées
    (test fort)."""

    def __init__(self, tache, k=None, dropout=None, variante="", exclure=()):
        super().__init__()
        ordinal = tache == "ordinal"
        k, dropout = k or C.K[tache], C.DROPOUT[tache] if dropout is None else dropout
        self.selecteur = Selecteur(variante == "libre")
        self.transformer = Transformer(k, dropout, couches=0 if variante == "sans_transformer" else 2)
        self.fixe, self.sans_litterature = variante == "fixe", variante == "sans_litterature"
        self.sans = Tete(D, dropout, ordinal, variante == "softmax")
        self.avec = Tete(D + 2, dropout, ordinal, variante == "softmax")
        self.register_buffer("masque", torch.tensor([float(z not in exclure) for z in charger_zones()[0]]), False)

    def poids(self, entrees_sel):
        if self.fixe:   # poids proches de 1, classés par le score des cartes
            return (1 + 1e-3 * entrees_sel[..., 0]) * self.masque
        if self.sans_litterature:
            entrees_sel = torch.cat([entrees_sel[..., :1], torch.zeros_like(entrees_sel[..., 1:2]),
                                     entrees_sel[..., 2:]], -1)
        return self.selecteur(entrees_sel) * self.masque

    def forward(self, feats, entrees_sel, age_sexe):
        resume = self.transformer(feats, self.poids(entrees_sel))
        return self.sans(resume), self.avec(torch.cat([resume, age_sexe], 1))


def entrees_selection(mesures, tache, pli, mesures_train):
    """Entrées du sélecteur [N, 113, 7] : score des cartes, score littérature, tanh(2 d moyen), taille,
    puis les 3 mesures du patient centrées-réduites sur l'entraînement du fold."""
    zones = charger_zones()[0]
    scores = pd.read_csv(C.SCORES / "zones_scores.csv").set_index("nom").loc[zones]
    taches = list(C.TACHES) if tache == "ordinal" else [tache]
    score = np.mean([scores[f"score_{t}_pli{pli}"] for t in taches], 0)
    d_moyen = np.mean([scores[f"d_moyen_{t}_pli{pli}"] for t in taches], 0)
    fixes = np.stack([score, scores["litterature"], np.tanh(2 * d_moyen), np.log10(scores["voxels"]) - 4], 1)
    patient = []
    for m in ("intensite", "lcr", "cerveau"):
        col = [f"{m}__{z}" for z in zones]
        x, xt = mesures[col].to_numpy(np.float32), mesures_train[col].to_numpy(np.float32)
        patient.append((x - xt.mean(0)) / (xt.std(0) + 1e-6))
    return np.concatenate([np.broadcast_to(fixes[None], (len(x), *fixes.shape)), np.stack(patient, -1)],
                          -1).astype(np.float32)


def age_sexe(sujets, train):
    age = (sujets["age"].to_numpy() - train["age"].mean()) / train["age"].std()
    return np.stack([age, sujets["sexe"].to_numpy() * 2.0 - 1], 1).astype(np.float32)


def perte_cumulee(cumul, y, poids_classe):
    """Cross-entropy sur les sorties « classe > j », pondérée pour équilibrer les classes."""
    cibles = (y[..., None] > torch.arange(cumul.shape[-1], device=y.device)).float()
    par_sujet = F.binary_cross_entropy_with_logits(cumul, cibles, reduction="none").sum(-1)
    w = poids_classe[y]
    return (par_sujet * w).sum() / w.sum()


@torch.no_grad()
def encoder_tous(encodeur, zones, indices, batch=8):
    """Vecteurs des 113 zones pour les sujets `indices`."""
    encodeur.eval()
    feats = []
    for i in range(0, len(indices), batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feats.append(encodeur(zones.cubes(indices[i:i + batch]))[0].float())
    return torch.cat(feats)
