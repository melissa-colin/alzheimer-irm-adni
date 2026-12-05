# Résultats du run `o4_zero` (ordinal, 5 plis)

## Tête sans âge/sexe

- validation : ba4 0.459 ± 0.047, kappa 0.542 ± 0.041, a_une_classe_pres 0.831 ± 0.022
- **test** : ba4 0.374 [0.29, 0.447], kappa 0.556 [0.438, 0.654], a_une_classe_pres 0.868 [0.812, 0.917]
- AUC du score de gravité : CN/AD 0.904, sMCI/pMCI 0.676
- gravité moyenne par classe (0 à 3) : {'CN': 1.089, 'sMCI': 1.302, 'pMCI': 1.686, 'AD': 2.085}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    17    19     8   2
sMCI   9     7     7   3
pMCI   2    10    13   9
AD     1     3    16  18
```

## Tête avec âge/sexe

- validation : ba4 0.472 ± 0.043, kappa 0.567 ± 0.078, a_une_classe_pres 0.833 ± 0.027
- **test** : ba4 0.43 [0.35, 0.507], kappa 0.61 [0.497, 0.706], a_une_classe_pres 0.868 [0.812, 0.924]
- AUC du score de gravité : CN/AD 0.923, sMCI/pMCI 0.691
- gravité moyenne par classe (0 à 3) : {'CN': 1.041, 'sMCI': 1.315, 'pMCI': 1.733, 'AD': 2.143}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    21    15     8   2
sMCI   9     7     7   3
pMCI   3     7    15   9
AD     0     3    14  21
```
