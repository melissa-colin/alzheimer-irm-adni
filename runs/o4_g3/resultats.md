# Résultats du run `o4_g3` (ordinal, 5 plis)

## Tête sans âge/sexe

- validation : ba4 0.456 ± 0.044, kappa 0.568 ± 0.086, a_une_classe_pres 0.866 ± 0.026
- **test** : ba4 0.424 [0.339, 0.503], kappa 0.591 [0.471, 0.689], a_une_classe_pres 0.882 [0.826, 0.931]
- AUC du score de gravité : CN/AD 0.895, sMCI/pMCI 0.682
- gravité moyenne par classe (0 à 3) : {'CN': 1.028, 'sMCI': 1.307, 'pMCI': 1.666, 'AD': 2.034}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    21    16     7   2
sMCI   7    10     7   2
pMCI   2    11    13   8
AD     1     3    16  18
```

## Tête avec âge/sexe

- validation : ba4 0.474 ± 0.027, kappa 0.605 ± 0.071, a_une_classe_pres 0.877 ± 0.014
- **test** : ba4 0.446 [0.364, 0.527], kappa 0.607 [0.486, 0.702], a_une_classe_pres 0.875 [0.819, 0.924]
- AUC du score de gravité : CN/AD 0.916, sMCI/pMCI 0.697
- gravité moyenne par classe (0 à 3) : {'CN': 0.972, 'sMCI': 1.31, 'pMCI': 1.697, 'AD': 2.073}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    23    15     6   2
sMCI   7     9     6   4
pMCI   2    10    14   8
AD     1     3    14  20
```
