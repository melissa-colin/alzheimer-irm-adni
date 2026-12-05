# Résultats du run `o4_zero_sans_hasard0` (ordinal, 5 plis)

## Tête sans âge/sexe

- validation : ba4 0.457 ± 0.04, kappa 0.579 ± 0.057, a_une_classe_pres 0.842 ± 0.024
- **test** : ba4 0.403 [0.326, 0.477], kappa 0.548 [0.423, 0.657], a_une_classe_pres 0.847 [0.792, 0.903]
- AUC du score de gravité : CN/AD 0.887, sMCI/pMCI 0.653
- gravité moyenne par classe (0 à 3) : {'CN': 1.069, 'sMCI': 1.394, 'pMCI': 1.731, 'AD': 2.104}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    19    18     6   3
sMCI   7     7     7   5
pMCI   4     9    11  10
AD     2     2    11  23
```

## Tête avec âge/sexe

- validation : ba4 0.458 ± 0.045, kappa 0.59 ± 0.058, a_une_classe_pres 0.85 ± 0.03
- **test** : ba4 0.429 [0.351, 0.504], kappa 0.589 [0.471, 0.69], a_une_classe_pres 0.861 [0.806, 0.917]
- AUC du score de gravité : CN/AD 0.899, sMCI/pMCI 0.663
- gravité moyenne par classe (0 à 3) : {'CN': 1.027, 'sMCI': 1.403, 'pMCI': 1.744, 'AD': 2.122}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    22    16     5   3
sMCI   7     8     6   5
pMCI   3    10    11  10
AD     1     3    11  23
```
