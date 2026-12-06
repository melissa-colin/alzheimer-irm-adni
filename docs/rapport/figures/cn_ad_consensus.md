# Explicabilité du run `experiences/cn_ad_ajuste_k16` : consensus entre méthodes

Top 8 par méthode ; zone sûre si dans le top d'au moins 75% des 8 méthodes de décision (attention_brute, attention_rollout, attention_gradient, occlusion, ig_features, permutation, voxels_ig, voxels_gradxentree).

## Zones sûres

- amygdala_G : 8/8 méthodes, rang moyen 1.9, rang données 14
- parahippocampal_gyrus_anterior_division_G : 8/8 méthodes, rang moyen 2.1, rang données 10
- hippocampus_G : 8/8 méthodes, rang moyen 3.1, rang données 3
- hippocampus_D : 8/8 méthodes, rang moyen 4.1, rang données 4
- parahippocampal_gyrus_anterior_division_D : 8/8 méthodes, rang moyen 5.1, rang données 12
- planum_polare_G : 8/8 méthodes, rang moyen 6.2, rang données 5
- temporal_occipital_fusiform_cortex_D : 6/8 méthodes, rang moyen 7.9, rang données 17
- heschl_s_gyrus_includes_h1_and_h2_D : 6/8 méthodes, rang moyen 19.2, rang données 11

## Zones discutées (top 8 d'au moins 25 % des méthodes)

- planum_polare_D : 2/8 méthodes (attention_gradient, permutation)

Grading (AUC de chaque zone seule, ante hoc) contre le rang moyen du consensus : Spearman 0.91

## Accord entre méthodes (Spearman sur les 17 zones gardées)

```
                      attention_brute  attention_rollout  attention_gradient  occlusion  ig_features  permutation  voxels_ig  voxels_gradxentree  donnees_d  selection_frequence  selection_gradxpoids  grading
attention_brute                  1.00               0.80                0.53       0.80         0.79         0.65       0.64                0.55       0.49                 0.54                  0.58     0.59
attention_rollout                0.80               1.00                0.76       0.91         0.88         0.74       0.83                0.84       0.06                 0.13                  0.76     0.75
attention_gradient               0.53               0.76                1.00       0.68         0.71         0.64       0.90                0.82      -0.22                -0.17                  0.79     0.87
occlusion                        0.80               0.91                0.68       1.00         0.98         0.72       0.82                0.88       0.22                 0.15                  0.63     0.76
ig_features                      0.79               0.88                0.71       0.98         1.00         0.74       0.86                0.88       0.19                 0.15                  0.67     0.79
permutation                      0.65               0.74                0.64       0.72         0.74         1.00       0.73                0.68      -0.17                -0.16                  0.73     0.71
voxels_ig                        0.64               0.83                0.90       0.82         0.86         0.73       1.00                0.94      -0.03                -0.08                  0.77     0.95
voxels_gradxentree               0.55               0.84                0.82       0.88         0.88         0.68       0.94                1.00      -0.11                -0.19                  0.71     0.88
donnees_d                        0.49               0.06               -0.22       0.22         0.19        -0.17      -0.03               -0.11       1.00                 0.85                 -0.19    -0.04
selection_frequence              0.54               0.13               -0.17       0.15         0.15        -0.16      -0.08               -0.19       0.85                 1.00                 -0.05    -0.17
selection_gradxpoids             0.58               0.76                0.79       0.63         0.67         0.73       0.77                0.71      -0.19                -0.05                  1.00     0.69
grading                          0.59               0.75                0.87       0.76         0.79         0.71       0.95                0.88      -0.04                -0.17                  0.69     1.00
```

## Voxels

- Spearman sur les voxels des zones gardées : IG / gradient × entrée 0.98, IG / |d| des données 0.13
- voxels dans le top 5 % des trois sources : 23048 (28% du top IG)
- zones qui en contiennent le plus : hippocampus_D (3811), hippocampus_G (3804), parahippocampal_gyrus_anterior_division_G (2074), caudate_G (1487), planum_polare_G (1481), parahippocampal_gyrus_anterior_division_D (1455), caudate_D (868), amygdala_G (780), heschl_s_gyrus_includes_h1_and_h2_D (771), lateral_ventricle_G (688)
- contrôle modèle aléatoire : Spearman IG vrai / IG aléatoire = 0.75 (proche de 1 = carte qui ne dépend pas du modèle)
