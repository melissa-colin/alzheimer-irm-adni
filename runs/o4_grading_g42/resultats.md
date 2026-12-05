# Résultats du run `o4_grading_g42` (ordinal, 5 plis)

## Tête sans âge/sexe

- validation : ba4 0.469 ± 0.048, kappa 0.577 ± 0.072, a_une_classe_pres 0.843 ± 0.025
- **test** : ba4 0.362 [0.287, 0.437], kappa 0.597 [0.492, 0.69], a_une_classe_pres 0.868 [0.812, 0.924]
- AUC du score de gravité : CN/AD 0.928, sMCI/pMCI 0.681
- gravité moyenne par classe (0 à 3) : {'CN': 1.021, 'sMCI': 1.322, 'pMCI': 1.71, 'AD': 2.119}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    20    17     8   1
sMCI   9     5     8   4
pMCI   2    11    10  11
AD     0     4    14  20
```

## Tête avec âge/sexe

- validation : ba4 0.47 ± 0.036, kappa 0.602 ± 0.069, a_une_classe_pres 0.852 ± 0.023
- **test** : ba4 0.364 [0.286, 0.439], kappa 0.603 [0.497, 0.695], a_une_classe_pres 0.875 [0.819, 0.924]
- AUC du score de gravité : CN/AD 0.939, sMCI/pMCI 0.682
- gravité moyenne par classe (0 à 3) : {'CN': 0.995, 'sMCI': 1.316, 'pMCI': 1.717, 'AD': 2.133}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    20    17     8   1
sMCI   9     6     8   3
pMCI   2    12     9  11
AD     0     4    14  20
```
