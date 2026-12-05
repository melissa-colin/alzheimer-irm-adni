"""Les deux têtes sur le résumé du transformer, et le modèle complet.

- tête « sans » : l'image seule (le résumé du CLS) ;
- tête « avec » : le résumé + l'âge (centré-réduit sur le train) et le sexe (±1).
Les deux sont entraînées ensemble et évaluées séparément : l'écart mesure ce qu'apportent
l'âge et le sexe.

Binaire : chaque tête donne un logit. Ordinal (CN < sMCI < pMCI < AD), style CORAL : un score
de gravité s et 3 seuils ordonnés, P(classe > j) = sigmoïde(s - b_j).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Seuils(nn.Module):
    """3 seuils ordonnés b1 < b2 < b3 : b2 = b1 + softplus(δ2), b3 = b2 + softplus(δ3)."""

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
    """Un score (B) ; en ordinal, les logits cumulés score - seuils (B×3)."""

    def __init__(self, d_entree, dropout, ordinal):
        super().__init__()
        self.score = mlp(d_entree, dropout)
        self.seuils = Seuils() if ordinal else None

    def forward(self, x):
        s = self.score(x)
        return s.squeeze(-1) if self.seuils is None else s - self.seuils()


class ModeleComplet(nn.Module):
    """Sélecteur -> transformer -> deux têtes. masque : 0 pour les zones interdites au modèle
    (option --exclure) ; leur poids est mis à 0, elles ne sont jamais gardées."""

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
