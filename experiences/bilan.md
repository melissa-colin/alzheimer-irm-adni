# Expériences complémentaires

## CN/AD : graines du modèle v1 (5 graines)

Tête sans âge/sexe :

|  | val BA | val AUC | test BA | test AUC | test AUC MCI |
|---|---|---|---|---|---|
| graines : moyenne ± é.-t. | 0.815 ± 0.014 | 0.906 ± 0.004 | 0.844 ± 0.014 | 0.884 ± 0.007 | 0.663 ± 0.010 |
| ensemble des graines | 0.833 | 0.917 | 0.850 | 0.887 | 0.662 |

Tête avec âge/sexe :

|  | val BA | val AUC | test BA | test AUC | test AUC MCI |
|---|---|---|---|---|---|
| graines : moyenne ± é.-t. | 0.819 ± 0.007 | 0.917 ± 0.003 | 0.844 ± 0.012 | 0.899 ± 0.007 | 0.668 ± 0.010 |
| ensemble des graines | 0.826 | 0.925 | 0.860 | 0.898 | 0.667 |

## CN/AD : CNN resnet_bn de la PR (poids reçus), mêmes têtes (5 graines)

Tête sans âge/sexe :

|  | val BA | val AUC | test BA | test AUC | test AUC MCI |
|---|---|---|---|---|---|
| graines : moyenne ± é.-t. | 0.803 ± 0.017 | 0.897 ± 0.003 | 0.837 ± 0.014 | 0.886 ± 0.012 | 0.669 ± 0.015 |
| ensemble des graines | 0.816 | 0.902 | 0.836 | 0.890 | 0.664 |

Tête avec âge/sexe :

|  | val BA | val AUC | test BA | test AUC | test AUC MCI |
|---|---|---|---|---|---|
| graines : moyenne ± é.-t. | 0.804 ± 0.017 | 0.907 ± 0.007 | 0.839 ± 0.010 | 0.892 ± 0.013 | 0.670 ± 0.013 |
| ensemble des graines | 0.816 | 0.906 | 0.850 | 0.893 | 0.667 |

## CN/AD : sélecteur guidé par le grading (5 graines)

Tête sans âge/sexe :

|  | val BA | val AUC | test BA | test AUC | test AUC MCI |
|---|---|---|---|---|---|
| graines : moyenne ± é.-t. | 0.819 ± 0.008 | 0.903 ± 0.002 | 0.833 ± 0.016 | 0.904 ± 0.011 | 0.630 ± 0.010 |
| ensemble des graines | 0.820 | 0.909 | 0.836 | 0.907 | 0.632 |

Tête avec âge/sexe :

|  | val BA | val AUC | test BA | test AUC | test AUC MCI |
|---|---|---|---|---|---|
| graines : moyenne ± é.-t. | 0.823 ± 0.007 | 0.910 ± 0.003 | 0.847 ± 0.014 | 0.914 ± 0.009 | 0.635 ± 0.012 |
| ensemble des graines | 0.822 | 0.913 | 0.847 | 0.920 | 0.633 |

## 4 classes : graines du modèle o4_zero (5 graines)

Tête sans âge/sexe :

|  | val BA4 | val kappa | test BA4 | test kappa | test AUC CN/AD | test AUC sMCI/pMCI |
|---|---|---|---|---|---|---|
| graines : moyenne ± é.-t. | 0.459 ± 0.002 | 0.560 ± 0.011 | 0.411 ± 0.019 | 0.575 ± 0.014 | 0.897 ± 0.006 | 0.682 ± 0.008 |
| ensemble des graines | 0.445 | 0.575 | 0.420 | 0.599 | 0.895 | 0.676 |

Tête avec âge/sexe :

|  | val BA4 | val kappa | test BA4 | test kappa | test AUC CN/AD | test AUC sMCI/pMCI |
|---|---|---|---|---|---|---|
| graines : moyenne ± é.-t. | 0.467 ± 0.007 | 0.581 ± 0.015 | 0.430 ± 0.010 | 0.604 ± 0.008 | 0.916 ± 0.009 | 0.695 ± 0.010 |
| ensemble des graines | 0.465 | 0.600 | 0.453 | 0.622 | 0.918 | 0.692 |

## 4 classes : sélecteur guidé par le grading (5 graines)

Tête sans âge/sexe :

|  | val BA4 | val kappa | test BA4 | test kappa | test AUC CN/AD | test AUC sMCI/pMCI |
|---|---|---|---|---|---|---|
| graines : moyenne ± é.-t. | 0.479 ± 0.006 | 0.575 ± 0.007 | 0.376 ± 0.023 | 0.585 ± 0.014 | 0.920 ± 0.007 | 0.670 ± 0.007 |
| ensemble des graines | 0.469 | 0.585 | 0.395 | 0.596 | 0.920 | 0.663 |

Tête avec âge/sexe :

|  | val BA4 | val kappa | test BA4 | test kappa | test AUC CN/AD | test AUC sMCI/pMCI |
|---|---|---|---|---|---|---|
| graines : moyenne ± é.-t. | 0.482 ± 0.007 | 0.595 ± 0.006 | 0.372 ± 0.014 | 0.600 ± 0.012 | 0.931 ± 0.006 | 0.670 ± 0.009 |
| ensemble des graines | 0.471 | 0.591 | 0.391 | 0.611 | 0.933 | 0.671 |

## Test fort : réentraîner sans les zones sûres (tête sans âge/sexe)

Référence `v1` : val BA 0.843, val AUC 0.910 ; test BA 0.865, test AUC 0.893, test AUC MCI 0.679

| run | val BA | val AUC | test BA | test AUC | test AUC MCI |
|---|---|---|---|---|---|
| v1_sans_sures | 0.804 (-0.039) | 0.873 (-0.037) | 0.740 (-0.125) | 0.864 (-0.029) | 0.628 (-0.051) |
| v1_sans_hasard0 | 0.797 (-0.046) | 0.920 (+0.010) | 0.871 (+0.006) | 0.930 (+0.037) | 0.656 (-0.023) |
| v1_sans_hasard1 | 0.825 (-0.018) | 0.902 (-0.008) | 0.826 (-0.039) | 0.899 (+0.006) | 0.665 (-0.014) |
| v1_sans_hasard2 | 0.789 (-0.054) | 0.886 (-0.024) | 0.797 (-0.068) | 0.869 (-0.024) | 0.633 (-0.046) |

Référence `o4_zero` : val BA4 0.459, val kappa 0.542 ; test BA4 0.374, test kappa 0.556, test AUC CN/AD 0.904, test AUC sMCI/pMCI 0.676

| run | val BA4 | val kappa | test BA4 | test kappa | test AUC CN/AD | test AUC sMCI/pMCI |
|---|---|---|---|---|---|---|
| o4_zero_sans_sures | 0.426 (-0.033) | 0.508 (-0.034) | 0.410 (+0.036) | 0.498 (-0.058) | 0.866 (-0.038) | 0.660 (-0.016) |
| o4_zero_sans_hasard0 | 0.457 (-0.002) | 0.579 (+0.037) | 0.403 (+0.029) | 0.548 (-0.008) | 0.887 (-0.017) | 0.653 (-0.023) |
| o4_zero_sans_hasard1 | 0.435 (-0.024) | 0.524 (-0.018) | 0.412 (+0.038) | 0.580 (+0.024) | 0.911 (+0.007) | 0.672 (-0.004) |
| o4_zero_sans_hasard2 | 0.469 (+0.010) | 0.598 (+0.056) | 0.456 (+0.082) | 0.582 (+0.026) | 0.906 (+0.002) | 0.680 (+0.004) |

