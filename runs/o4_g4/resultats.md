# Résultats du run `o4_g4` (ordinal, 5 plis)

## Tête sans âge/sexe

- validation : ba4 0.46 ± 0.037, kappa 0.559 ± 0.043, a_une_classe_pres 0.831 ± 0.004
- **test** : ba4 0.429 [0.35, 0.51], kappa 0.581 [0.459, 0.693], a_une_classe_pres 0.875 [0.819, 0.924]
- AUC du score de gravité : CN/AD 0.903, sMCI/pMCI 0.692
- gravité moyenne par classe (0 à 3) : {'CN': 1.066, 'sMCI': 1.349, 'pMCI': 1.77, 'AD': 2.138}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    20    15     8   3
sMCI   8     6     9   3
pMCI   2     7    16   9
AD     2     0    14  22
```

## Tête avec âge/sexe

- validation : ba4 0.457 ± 0.051, kappa 0.568 ± 0.062, a_une_classe_pres 0.83 ± 0.007
- **test** : ba4 0.433 [0.354, 0.509], kappa 0.602 [0.482, 0.703], a_une_classe_pres 0.868 [0.812, 0.917]
- AUC du score de gravité : CN/AD 0.926, sMCI/pMCI 0.708
- gravité moyenne par classe (0 à 3) : {'CN': 1.01, 'sMCI': 1.346, 'pMCI': 1.798, 'AD': 2.167}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    22    13     9   2
sMCI   8     6     8   4
pMCI   2     7    16   9
AD     1     1    15  21
```
