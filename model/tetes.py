"""Les deux têtes sur le résumé du transformer, et le modèle complet.

- tête « sans » : l'image seule (le résumé du CLS) ;
- tête « avec » : le résumé + l'âge (centré-réduit sur le train) et le sexe (±1).
Les deux sont entraînées ensemble et évaluées séparément : l'écart mesure ce qu'apportent
l'âge et le sexe (sur ADNI, groupes appariés : âge + sexe seuls donnent BA 0,52 en CN/AD).

Tâche binaire : chaque tête donne un logit. Tâche ordinale (CN < sMCI < pMCI < AD), style
CORAL : un score de gravité s et 3 seuils ordonnés, P(classe > j) = sigmoïde(s - b_j).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(d_entree, cache, dropout):
    return nn.Sequential(nn.Dropout(dropout), nn.Linear(d_entree, cache), nn.GELU(), nn.Dropout(dropout),
                         nn.Linear(cache, 1))


class TeteOrdinale(nn.Module):
    def __init__(self, d_entree, cache=64, dropout=0.2):
        super().__init__()
        self.score = mlp(d_entree, cache, dropout)
        self.b1 = nn.Parameter(torch.tensor(-1.0))
        self.ecarts = nn.Parameter(torch.ones(2))    # b2 = b1 + softplus(δ2), b3 = b2 + softplus(δ3)

    def seuils(self):
        return torch.cat([self.b1[None], self.b1 + torch.cumsum(F.softplus(self.ecarts), 0)])

    def forward(self, x):
        """-> logits cumulés B×3."""
        return self.score(x) - self.seuils()[None]


class DeuxTetes(nn.Module):
    def __init__(self, d=128, cache=64, dropout=0.2, ordinal=False):
        super().__init__()
        tete = (lambda n: TeteOrdinale(n, cache, dropout)) if ordinal else (lambda n: mlp(n, cache, dropout))
        self.sans, self.avec = tete(d), tete(d + 2)

    def forward(self, resume, age_sexe):
        """-> (sortie sans, sortie avec) : logits B (binaire) ou logits cumulés B×3 (ordinal)."""
        sans, avec = self.sans(resume), self.avec(torch.cat([resume, age_sexe], 1))
        return (sans, avec) if sans.shape[-1] > 1 else (sans.squeeze(-1), avec.squeeze(-1))


class ModeleComplet(nn.Module):
    """Sélecteur -> transformer -> deux têtes. masque (K, optionnel) : 0 pour les zones que le
    modèle n'a pas le droit d'utiliser (leur poids est mis à 0, elles ne sont jamais gardées)."""

    def __init__(self, selecteur, transformer, tetes, masque=None):
        super().__init__()
        self.selecteur, self.transformer, self.tetes = selecteur, transformer, tetes
        self.register_buffer("masque", masque, persistent=False)

    def poids(self, entrees_sel):
        """Poids du sélecteur, zones interdites à 0."""
        poids = self.selecteur(entrees_sel)
        return poids if self.masque is None else poids * self.masque

    def forward(self, feats, entrees_sel, age_sexe):
        poids = self.poids(entrees_sel)
        sans, avec = self.tetes(self.transformer(feats, poids), age_sexe)
        return sans, avec, poids
