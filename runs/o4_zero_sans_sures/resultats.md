# Résultats du run `o4_zero_sans_sures` (ordinal, 5 plis)

## Tête sans âge/sexe

- validation : ba4 0.426 ± 0.034, kappa 0.508 ± 0.054, a_une_classe_pres 0.842 ± 0.035
- **test** : ba4 0.41 [0.328, 0.491], kappa 0.498 [0.36, 0.61], a_une_classe_pres 0.847 [0.785, 0.903]
- AUC du score de gravité : CN/AD 0.866, sMCI/pMCI 0.66
- gravité moyenne par classe (0 à 3) : {'CN': 1.172, 'sMCI': 1.329, 'pMCI': 1.669, 'AD': 2.032}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    12    24     7   3
sMCI   5    13     6   2
pMCI   2    13    12   7
AD     1     7    10  20
```

## Tête avec âge/sexe

- validation : ba4 0.448 ± 0.029, kappa 0.534 ± 0.055, a_une_classe_pres 0.84 ± 0.034
- **test** : ba4 0.436 [0.354, 0.519], kappa 0.545 [0.417, 0.65], a_une_classe_pres 0.847 [0.792, 0.903]
- AUC du score de gravité : CN/AD 0.886, sMCI/pMCI 0.669
- gravité moyenne par classe (0 à 3) : {'CN': 1.119, 'sMCI': 1.315, 'pMCI': 1.673, 'AD': 2.044}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    17    21     6   2
sMCI   4    13     7   2
pMCI   3    11    11   9
AD     1     8     8  21
```
