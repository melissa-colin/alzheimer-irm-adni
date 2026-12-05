# Résultats du run `o4_zero_sans_hasard2` (ordinal, 5 plis)

## Tête sans âge/sexe

- validation : ba4 0.469 ± 0.053, kappa 0.598 ± 0.052, a_une_classe_pres 0.85 ± 0.023
- **test** : ba4 0.456 [0.375, 0.537], kappa 0.582 [0.459, 0.686], a_une_classe_pres 0.854 [0.792, 0.91]
- AUC du score de gravité : CN/AD 0.906, sMCI/pMCI 0.68
- gravité moyenne par classe (0 à 3) : {'CN': 1.099, 'sMCI': 1.397, 'pMCI': 1.843, 'AD': 2.181}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    18    18     7   3
sMCI   6     8     7   5
pMCI   2     8    15   9
AD     1     3     8  26
```

## Tête avec âge/sexe

- validation : ba4 0.484 ± 0.044, kappa 0.621 ± 0.053, a_une_classe_pres 0.857 ± 0.01
- **test** : ba4 0.475 [0.395, 0.551], kappa 0.624 [0.508, 0.725], a_une_classe_pres 0.861 [0.806, 0.917]
- AUC du score de gravité : CN/AD 0.918, sMCI/pMCI 0.709
- gravité moyenne par classe (0 à 3) : {'CN': 1.062, 'sMCI': 1.416, 'pMCI': 1.872, 'AD': 2.213}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    24    12     7   3
sMCI   7     6     8   5
pMCI   2     7    14  11
AD     1     2     7  28
```
