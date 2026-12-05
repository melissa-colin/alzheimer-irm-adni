# Résultats du run `o4_grading_ens5` (ordinal, 5 plis)

## Tête sans âge/sexe

- validation : ba4 0.469 ± 0.03, kappa 0.585 ± 0.066, a_une_classe_pres 0.847 ± 0.026
- **test** : ba4 0.395 [0.316, 0.476], kappa 0.596 [0.485, 0.692], a_une_classe_pres 0.861 [0.806, 0.917]
- AUC du score de gravité : CN/AD 0.92, sMCI/pMCI 0.663
- gravité moyenne par classe (0 à 3) : {'CN': 1.075, 'sMCI': 1.39, 'pMCI': 1.74, 'AD': 2.132}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    19    18     7   2
sMCI   8     7     6   5
pMCI   2    10    10  12
AD     0     4    11  23
```

## Tête avec âge/sexe

- validation : ba4 0.471 ± 0.028, kappa 0.591 ± 0.078, a_une_classe_pres 0.849 ± 0.034
- **test** : ba4 0.391 [0.314, 0.467], kappa 0.611 [0.501, 0.705], a_une_classe_pres 0.875 [0.819, 0.924]
- AUC du score de gravité : CN/AD 0.933, sMCI/pMCI 0.671
- gravité moyenne par classe (0 à 3) : {'CN': 1.038, 'sMCI': 1.389, 'pMCI': 1.749, 'AD': 2.151}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    20    17     7   2
sMCI   9     6     7   4
pMCI   2    11    10  11
AD     0     3    12  23
```
