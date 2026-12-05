# Résultats du run `o4_grading_g2` (ordinal, 5 plis)

## Tête sans âge/sexe

- validation : ba4 0.478 ± 0.027, kappa 0.563 ± 0.074, a_une_classe_pres 0.831 ± 0.034
- **test** : ba4 0.374 [0.3, 0.452], kappa 0.572 [0.458, 0.672], a_une_classe_pres 0.868 [0.812, 0.917]
- AUC du score de gravité : CN/AD 0.914, sMCI/pMCI 0.661
- gravité moyenne par classe (0 à 3) : {'CN': 1.096, 'sMCI': 1.42, 'pMCI': 1.73, 'AD': 2.14}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    16    21     6   3
sMCI   6     8     8   4
pMCI   2    11     8  13
AD     0     4    11  23
```

## Tête avec âge/sexe

- validation : ba4 0.489 ± 0.044, kappa 0.59 ± 0.074, a_une_classe_pres 0.845 ± 0.032
- **test** : ba4 0.363 [0.289, 0.435], kappa 0.587 [0.472, 0.684], a_une_classe_pres 0.868 [0.812, 0.917]
- AUC du score de gravité : CN/AD 0.924, sMCI/pMCI 0.656
- gravité moyenne par classe (0 à 3) : {'CN': 1.051, 'sMCI': 1.419, 'pMCI': 1.735, 'AD': 2.159}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    19    18     6   3
sMCI   8     6     8   4
pMCI   2    12     6  14
AD     0     4    10  24
```
