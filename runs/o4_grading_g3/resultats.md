# Résultats du run `o4_grading_g3` (ordinal, 5 plis)

## Tête sans âge/sexe

- validation : ba4 0.486 ± 0.048, kappa 0.578 ± 0.082, a_une_classe_pres 0.831 ± 0.03
- **test** : ba4 0.367 [0.289, 0.445], kappa 0.587 [0.475, 0.684], a_une_classe_pres 0.868 [0.812, 0.924]
- AUC du score de gravité : CN/AD 0.928, sMCI/pMCI 0.665
- gravité moyenne par classe (0 à 3) : {'CN': 1.067, 'sMCI': 1.403, 'pMCI': 1.735, 'AD': 2.118}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    18    19     7   2
sMCI   9     6     7   4
pMCI   2    10    10  12
AD     0     4    13  21
```

## Tête avec âge/sexe

- validation : ba4 0.481 ± 0.043, kappa 0.59 ± 0.09, a_une_classe_pres 0.837 ± 0.042
- **test** : ba4 0.363 [0.283, 0.44], kappa 0.594 [0.483, 0.689], a_une_classe_pres 0.868 [0.812, 0.924]
- AUC du score de gravité : CN/AD 0.935, sMCI/pMCI 0.669
- gravité moyenne par classe (0 à 3) : {'CN': 1.042, 'sMCI': 1.421, 'pMCI': 1.764, 'AD': 2.158}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    20    17     7   2
sMCI   8     6     8   4
pMCI   2    10     8  14
AD     0     4    13  21
```
