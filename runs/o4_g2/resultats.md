# Résultats du run `o4_g2` (ordinal, 5 plis)

## Tête sans âge/sexe

- validation : ba4 0.457 ± 0.036, kappa 0.558 ± 0.044, a_une_classe_pres 0.847 ± 0.022
- **test** : ba4 0.413 [0.328, 0.494], kappa 0.584 [0.457, 0.689], a_une_classe_pres 0.875 [0.819, 0.924]
- AUC du score de gravité : CN/AD 0.891, sMCI/pMCI 0.689
- gravité moyenne par classe (0 à 3) : {'CN': 1.009, 'sMCI': 1.233, 'pMCI': 1.621, 'AD': 2.023}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    24    12     8   2
sMCI   9     8     8   1
pMCI   3    12    11   8
AD     2     2    15  19
```

## Tête avec âge/sexe

- validation : ba4 0.462 ± 0.025, kappa 0.574 ± 0.064, a_une_classe_pres 0.859 ± 0.038
- **test** : ba4 0.427 [0.347, 0.505], kappa 0.61 [0.486, 0.706], a_une_classe_pres 0.882 [0.826, 0.931]
- AUC du score de gravité : CN/AD 0.914, sMCI/pMCI 0.699
- gravité moyenne par classe (0 à 3) : {'CN': 0.954, 'sMCI': 1.209, 'pMCI': 1.624, 'AD': 2.034}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    26    11     7   2
sMCI   9     9     7   1
pMCI   3    12    11   8
AD     1     3    16  18
```
