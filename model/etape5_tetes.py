"""Étape 5 : deux têtes de classification sur le résumé du transformer.

- tête « sans » : l'image seule (le résumé du CLS) ;
- tête « avec » : le résumé + l'âge (centré-réduit sur le train) et le sexe (±1).
Les deux sont entraînées ensemble (somme des deux pertes) et évaluées séparément : l'écart
entre les deux mesure ce qu'apportent l'âge et le sexe. Sur ce dataset, les groupes sont
appariés en âge et en sexe (âge + sexe seuls : accuracy équilibrée 0,52 en CN/AD).
"""
import torch
import torch.nn as nn


class DeuxTetes(nn.Module):
    def __init__(self, d=128, cache=64, dropout=0.2):
        super().__init__()
        self.sans = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, cache), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(cache, 1))
        self.avec = nn.Sequential(nn.Dropout(dropout), nn.Linear(d + 2, cache), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(cache, 1))

    def forward(self, resume, age_sexe):
        """resume : B×d, age_sexe : B×2 -> (logit sans, logit avec), chacun de taille B."""
        return self.sans(resume).squeeze(-1), self.avec(torch.cat([resume, age_sexe], 1)).squeeze(-1)


class ModeleComplet(nn.Module):
    """Sélecteur (étape 3) -> transformer (étape 4) -> deux têtes (étape 5)."""

    def __init__(self, selecteur, transformer, tetes):
        super().__init__()
        self.selecteur, self.transformer, self.tetes = selecteur, transformer, tetes

    def forward(self, feats, entrees_sel, age_sexe):
        poids = self.selecteur(entrees_sel)
        resume = self.transformer(feats, poids)
        sans, avec = self.tetes(resume, age_sexe)
        return sans, avec, poids
