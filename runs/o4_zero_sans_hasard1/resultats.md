# Résultats du run `o4_zero_sans_hasard1` (ordinal, 5 plis)

## Tête sans âge/sexe

- validation : ba4 0.435 ± 0.06, kappa 0.524 ± 0.094, a_une_classe_pres 0.826 ± 0.028
- **test** : ba4 0.412 [0.33, 0.491], kappa 0.58 [0.46, 0.683], a_une_classe_pres 0.889 [0.833, 0.938]
- AUC du score de gravité : CN/AD 0.911, sMCI/pMCI 0.672
- gravité moyenne par classe (0 à 3) : {'CN': 1.017, 'sMCI': 1.274, 'pMCI': 1.63, 'AD': 2.04}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    19    19     6   2
sMCI   7    10     8   1
pMCI   2    13    11   8
AD     2     3    13  20
```

## Tête avec âge/sexe

- validation : ba4 0.469 ± 0.036, kappa 0.55 ± 0.089, a_une_classe_pres 0.828 ± 0.039
- **test** : ba4 0.426 [0.339, 0.504], kappa 0.601 [0.479, 0.7], a_une_classe_pres 0.889 [0.833, 0.938]
- AUC du score de gravité : CN/AD 0.928, sMCI/pMCI 0.689
- gravité moyenne par classe (0 à 3) : {'CN': 0.945, 'sMCI': 1.253, 'pMCI': 1.635, 'AD': 2.057}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    21    17     6   2
sMCI   7    11     6   2
pMCI   2    13    11   8
AD     1     3    15  19
```
