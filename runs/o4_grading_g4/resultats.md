# Résultats du run `o4_grading_g4` (ordinal, 5 plis)

## Tête sans âge/sexe

- validation : ba4 0.479 ± 0.021, kappa 0.574 ± 0.076, a_une_classe_pres 0.838 ± 0.042
- **test** : ba4 0.355 [0.282, 0.434], kappa 0.566 [0.451, 0.664], a_une_classe_pres 0.861 [0.806, 0.917]
- AUC du score de gravité : CN/AD 0.912, sMCI/pMCI 0.671
- gravité moyenne par classe (0 à 3) : {'CN': 1.137, 'sMCI': 1.433, 'pMCI': 1.784, 'AD': 2.146}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    15    20     9   2
sMCI   8     5     9   4
pMCI   2    10    11  11
AD     0     3    13  22
```

## Tête avec âge/sexe

- validation : ba4 0.489 ± 0.041, kappa 0.601 ± 0.089, a_une_classe_pres 0.854 ± 0.057
- **test** : ba4 0.37 [0.294, 0.45], kappa 0.596 [0.486, 0.688], a_une_classe_pres 0.875 [0.819, 0.924]
- AUC du score de gravité : CN/AD 0.927, sMCI/pMCI 0.675
- gravité moyenne par classe (0 à 3) : {'CN': 1.088, 'sMCI': 1.423, 'pMCI': 1.791, 'AD': 2.16}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    19    18     7   2
sMCI   8     5     9   4
pMCI   2    10    11  11
AD     0     3    14  21
```
