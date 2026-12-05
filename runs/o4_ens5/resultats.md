# Résultats du run `o4_ens5` (ordinal, 5 plis)

## Tête sans âge/sexe

- validation : ba4 0.445 ± 0.044, kappa 0.575 ± 0.05, a_une_classe_pres 0.864 ± 0.007
- **test** : ba4 0.42 [0.34, 0.501], kappa 0.599 [0.485, 0.695], a_une_classe_pres 0.882 [0.826, 0.931]
- AUC du score de gravité : CN/AD 0.895, sMCI/pMCI 0.676
- gravité moyenne par classe (0 à 3) : {'CN': 1.053, 'sMCI': 1.306, 'pMCI': 1.692, 'AD': 2.079}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    20    17     7   2
sMCI   8     8     7   3
pMCI   2    10    14   8
AD     1     2    15  20
```

## Tête avec âge/sexe

- validation : ba4 0.465 ± 0.049, kappa 0.6 ± 0.062, a_une_classe_pres 0.866 ± 0.012
- **test** : ba4 0.453 [0.369, 0.528], kappa 0.622 [0.505, 0.717], a_une_classe_pres 0.882 [0.826, 0.931]
- AUC du score de gravité : CN/AD 0.918, sMCI/pMCI 0.692
- gravité moyenne par classe (0 à 3) : {'CN': 1.001, 'sMCI': 1.305, 'pMCI': 1.717, 'AD': 2.108}

Matrice de confusion (lignes = vrai, colonnes = prédit) :
```
      CN  sMCI  pMCI  AD
CN    23    14     7   2
sMCI   8     9     6   3
pMCI   2     9    14   9
AD     1     2    14  21
```
