# Résultats du run `o4_grading_g1` (ordinal, 5 plis)

## Tête sans âge/sexe

- validation : ba4 0.481 ± 0.035, kappa 0.584 ± 0.078, a_une_classe_pres 0.835 ± 0.029
- **test** : ba4 0.42 [0.343, 0.5], kappa 0.603 [0.492, 0.7], a_une_classe_pres 0.854 [0.799, 0.91]
- AUC du score de gravité : CN/AD 0.92, sMCI/pMCI 0.671
- gravité moyenne par classe (0 à 3) : {'CN': 1.055, 'sMCI': 1.372, 'pMCI': 1.739, 'AD': 2.139}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    21    15     8   2
sMCI   8     7     6   5
pMCI   2    10    11  11
AD     0     4    10  24
```

## Tête avec âge/sexe

- validation : ba4 0.481 ± 0.033, kappa 0.59 ± 0.087, a_une_classe_pres 0.833 ± 0.032
- **test** : ba4 0.4 [0.325, 0.475], kappa 0.622 [0.515, 0.714], a_une_classe_pres 0.875 [0.819, 0.924]
- AUC du score de gravité : CN/AD 0.928, sMCI/pMCI 0.67
- gravité moyenne par classe (0 à 3) : {'CN': 1.016, 'sMCI': 1.364, 'pMCI': 1.739, 'AD': 2.147}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    22    15     7   2
sMCI  10     5     7   4
pMCI   2    10    11  11
AD     0     3    12  23
```
