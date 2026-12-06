# Explicabilité du run `experiences/stades_resnet_ajuste` : consensus entre méthodes

Top 12 par méthode ; zone sûre si dans le top d'au moins 75% des 8 méthodes de décision (attention_brute, attention_rollout, attention_gradient, occlusion, ig_features, permutation, voxels_ig, voxels_gradxentree).

## Zones sûres

- amygdala_G : 8/8 méthodes, rang moyen 1.9, rang données 16
- hippocampus_G : 8/8 méthodes, rang moyen 2.8, rang données 6
- parahippocampal_gyrus_anterior_division_G : 8/8 méthodes, rang moyen 3.4, rang données 19
- amygdala_D : 8/8 méthodes, rang moyen 5.2, rang données 17
- hippocampus_D : 8/8 méthodes, rang moyen 5.4, rang données 8
- planum_temporale_D : 8/8 méthodes, rang moyen 6.0, rang données 14
- planum_polare_G : 8/8 méthodes, rang moyen 9.9, rang données 9
- temporal_occipital_fusiform_cortex_G : 7/8 méthodes, rang moyen 7.9, rang données 20
- parahippocampal_gyrus_anterior_division_D : 7/8 méthodes, rang moyen 11.0, rang données 22
- planum_polare_D : 6/8 méthodes, rang moyen 9.1, rang données 10

## Zones discutées (top 12 d'au moins 25 % des méthodes)

- lateral_ventricle_G : 5/8 méthodes (attention_brute, attention_rollout, attention_gradient, voxels_ig, voxels_gradxentree)
- lateral_ventricle_D : 5/8 méthodes (attention_brute, attention_rollout, attention_gradient, voxels_ig, voxels_gradxentree)
- parahippocampal_gyrus_posterior_division_G : 3/8 méthodes (occlusion, ig_features, permutation)
- temporal_fusiform_cortex_posterior_division_G : 3/8 méthodes (occlusion, ig_features, permutation)
- cingulate_gyrus_posterior_division_D : 2/8 méthodes (attention_brute, attention_gradient)

Grading (AUC de chaque zone seule, ante hoc) contre le rang moyen du consensus : Spearman 0.60

## Accord entre méthodes (Spearman sur les 23 zones gardées)

```
                      attention_brute  attention_rollout  attention_gradient  occlusion  ig_features  permutation  voxels_ig  voxels_gradxentree  donnees_d  selection_frequence  selection_gradxpoids  grading
attention_brute                  1.00               0.65                0.68       0.54         0.54         0.27       0.58                0.52       0.39                 0.65                  0.62     0.47
attention_rollout                0.65               1.00                0.91       0.96         0.95         0.80       0.92                0.96      -0.20                 0.08                  0.94     0.58
attention_gradient               0.68               0.91                1.00       0.90         0.91         0.69       0.86                0.85      -0.04                 0.15                  0.88     0.65
occlusion                        0.54               0.96                0.90       1.00         0.97         0.84       0.93                0.94      -0.25                -0.02                  0.92     0.62
ig_features                      0.54               0.95                0.91       0.97         1.00         0.83       0.96                0.93      -0.26                -0.04                  0.92     0.70
permutation                      0.27               0.80                0.69       0.84         0.83         1.00       0.75                0.75      -0.46                -0.15                  0.71     0.53
voxels_ig                        0.58               0.92                0.86       0.93         0.96         0.75       1.00                0.92      -0.13                 0.04                  0.88     0.62
voxels_gradxentree               0.52               0.96                0.85       0.94         0.93         0.75       0.92                1.00      -0.22                -0.03                  0.92     0.49
donnees_d                        0.39              -0.20               -0.04      -0.25        -0.26        -0.46      -0.13               -0.22       1.00                 0.66                 -0.09    -0.27
selection_frequence              0.65               0.08                0.15      -0.02        -0.04        -0.15       0.04               -0.03       0.66                 1.00                  0.10     0.02
selection_gradxpoids             0.62               0.94                0.88       0.92         0.92         0.71       0.88                0.92      -0.09                 0.10                  1.00     0.57
grading                          0.47               0.58                0.65       0.62         0.70         0.53       0.62                0.49      -0.27                 0.02                  0.57     1.00
```

## Voxels

- Spearman sur les voxels des zones gardées : IG / gradient × entrée 0.97, IG / |d| des données 0.06
- voxels dans le top 5 % des trois sources : 17873 (22% du top IG)
- zones qui en contiennent le plus : hippocampus_G (2923), hippocampus_D (2460), planum_polare_D (1592), planum_polare_G (1253), planum_temporale_D (936), parahippocampal_gyrus_anterior_division_G (803), lateral_ventricle_G (789), amygdala_D (677), parahippocampal_gyrus_anterior_division_D (600), amygdala_G (594)
- contrôle modèle aléatoire : Spearman IG vrai / IG aléatoire = 0.69 (proche de 1 = carte qui ne dépend pas du modèle)
