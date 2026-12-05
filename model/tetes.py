"""Les deux têtes (sans / avec âge et sexe) et le modèle complet ; en ordinal, un score et 3 seuils (CORAL)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Seuils(nn.Module):
    """Seuils ordonnés b1 < b2 < b3."""

    def __init__(self):
        super().__init__()
        self.b1 = nn.Parameter(torch.tensor(-1.0))
        self.ecarts = nn.Parameter(torch.ones(2))

    def forward(self):
        return torch.cat([self.b1[None], self.b1 + torch.cumsum(F.softplus(self.ecarts), 0)])


def mlp(d_entree, dropout):
    return nn.Sequential(nn.Dropout(dropout), nn.Linear(d_entree, 64), nn.GELU(), nn.Dropout(dropout),
                         nn.Linear(64, 1))


class Tete(nn.Module):
    def __init__(self, d_entree, dropout, ordinal):
        super().__init__()
        self.score = mlp(d_entree, dropout)
        self.seuils = Seuils() if ordinal else None

    def forward(self, x):
        s = self.score(x)
        return s.squeeze(-1) if self.seuils is None else s - self.seuils()


class ModeleComplet(nn.Module):
    """Sélecteur -> transformer -> deux têtes ; masque = 0 pour les zones de --exclure."""

    def __init__(self, selecteur, transformer, d, dropout, ordinal, masque):
        super().__init__()
        self.selecteur, self.transformer = selecteur, transformer
        self.sans, self.avec = Tete(d, dropout, ordinal), Tete(d + 2, dropout, ordinal)
        self.register_buffer("masque", masque)

    def poids(self, entrees_sel):
        return self.selecteur(entrees_sel) * self.masque

    def forward(self, feats, entrees_sel, age_sexe):
        resume = self.transformer(feats, self.poids(entrees_sel))
        return self.sans(resume), self.avec(torch.cat([resume, age_sexe], 1))
