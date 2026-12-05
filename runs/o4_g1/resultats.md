# Résultats du run `o4_g1` (ordinal, 5 plis)

## Tête sans âge/sexe

- validation : ba4 0.461 ± 0.045, kappa 0.575 ± 0.044, a_une_classe_pres 0.835 ± 0.029
- **test** : ba4 0.414 [0.336, 0.492], kappa 0.561 [0.432, 0.677], a_une_classe_pres 0.868 [0.812, 0.917]
- AUC du score de gravité : CN/AD 0.89, sMCI/pMCI 0.672
- gravité moyenne par classe (0 à 3) : {'CN': 1.07, 'sMCI': 1.339, 'pMCI': 1.716, 'AD': 2.113}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    21    15     6   4
sMCI   8     7     8   3
pMCI   3    10    12   9
AD     2     1    13  22
```

## Tête avec âge/sexe

- validation : ba4 0.472 ± 0.04, kappa 0.591 ± 0.053, a_une_classe_pres 0.837 ± 0.03
- **test** : ba4 0.414 [0.331, 0.49], kappa 0.589 [0.47, 0.69], a_une_classe_pres 0.868 [0.812, 0.917]
- AUC du score de gravité : CN/AD 0.899, sMCI/pMCI 0.678
- gravité moyenne par classe (0 à 3) : {'CN': 1.031, 'sMCI': 1.343, 'pMCI': 1.733, 'AD': 2.125}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    21    15     7   3
sMCI   9     7     7   3
pMCI   3    10    11  10
AD     1     2    12  23
```
