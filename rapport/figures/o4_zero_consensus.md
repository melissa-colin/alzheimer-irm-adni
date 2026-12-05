# Explicabilité du run `o4_zero` : consensus entre méthodes

Top 15 par méthode ; zone sûre si dans le top d'au moins 75% des 8 méthodes de décision (attention_brute, attention_rollout, attention_gradient, occlusion, ig_features, permutation, voxels_ig, voxels_gradxentree).

## Zones sûres

- hippocampus_G : 8/8 méthodes, rang moyen 1.0, rang données 6
- hippocampus_D : 8/8 méthodes, rang moyen 2.6, rang données 8
- temporal_occipital_fusiform_cortex_G : 8/8 méthodes, rang moyen 5.9, rang données 20
- planum_polare_G : 8/8 méthodes, rang moyen 9.5, rang données 9
- parahippocampal_gyrus_anterior_division_G : 7/8 méthodes, rang moyen 4.5, rang données 19
- amygdala_G : 7/8 méthodes, rang moyen 7.8, rang données 16
- planum_temporale_D : 7/8 méthodes, rang moyen 8.0, rang données 14
- accumbens_G : 7/8 méthodes, rang moyen 11.2, rang données 15
- amygdala_D : 6/8 méthodes, rang moyen 11.5, rang données 17

## Zones discutées (top N d'au moins 25 % des méthodes)

- heschl_s_gyrus_includes_h1_and_h2_D : 5/8 méthodes (attention_brute, attention_rollout, attention_gradient, voxels_ig, voxels_gradxentree)
- accumbens_D : 5/8 méthodes (attention_rollout, occlusion, ig_features, permutation, voxels_gradxentree)
- planum_polare_D : 5/8 méthodes (attention_brute, attention_rollout, attention_gradient, occlusion, voxels_ig)
- superior_temporal_gyrus_posterior_division_G : 5/8 méthodes (attention_gradient, occlusion, ig_features, voxels_ig, voxels_gradxentree)
- parahippocampal_gyrus_posterior_division_G : 4/8 méthodes (attention_rollout, occlusion, ig_features, permutation)
- superior_temporal_gyrus_posterior_division_D : 4/8 méthodes (occlusion, ig_features, voxels_ig, voxels_gradxentree)
- frontal_medial_cortex_D : 4/8 méthodes (attention_gradient, ig_features, voxels_ig, voxels_gradxentree)
- cingulate_gyrus_anterior_division_D : 3/8 méthodes (attention_gradient, voxels_ig, voxels_gradxentree)
- putamen_D : 3/8 méthodes (attention_brute, attention_gradient, permutation)
- putamen_G : 3/8 méthodes (attention_brute, attention_rollout, attention_gradient)
- cingulate_gyrus_posterior_division_G : 2/8 méthodes (permutation, voxels_gradxentree)
- temporal_fusiform_cortex_posterior_division_G : 2/8 méthodes (occlusion, ig_features)
- cingulate_gyrus_posterior_division_D : 2/8 méthodes (attention_brute, attention_rollout)

## Accord entre méthodes (Spearman sur les 24 zones gardées)

```
                      attention_brute  attention_rollout  attention_gradient  occlusion  ig_features  permutation  voxels_ig  voxels_gradxentree  donnees_d  selection_frequence  selection_gradxpoids
attention_brute                  1.00               0.49                0.54       0.16         0.14         0.15       0.21                0.20       0.52                 0.63                  0.29
attention_rollout                0.49               1.00                0.80       0.87         0.87         0.77       0.88                0.81      -0.14                -0.11                  0.92
attention_gradient               0.54               0.80                1.00       0.65         0.61         0.59       0.74                0.65       0.03                -0.01                  0.69
occlusion                        0.16               0.87                0.65       1.00         0.98         0.76       0.96                0.89      -0.34                -0.38                  0.92
ig_features                      0.14               0.87                0.61       0.98         1.00         0.81       0.95                0.91      -0.38                -0.40                  0.92
permutation                      0.15               0.77                0.59       0.76         0.81         1.00       0.72                0.69      -0.33                -0.30                  0.79
voxels_ig                        0.21               0.88                0.74       0.96         0.95         0.72       1.00                0.93      -0.31                -0.39                  0.88
voxels_gradxentree               0.20               0.81                0.65       0.89         0.91         0.69       0.93                1.00      -0.40                -0.45                  0.87
donnees_d                        0.52              -0.14                0.03      -0.34        -0.38        -0.33      -0.31               -0.40       1.00                 0.91                 -0.31
selection_frequence              0.63              -0.11               -0.01      -0.38        -0.40        -0.30      -0.39               -0.45       0.91                 1.00                 -0.26
selection_gradxpoids             0.29               0.92                0.69       0.92         0.92         0.79       0.88                0.87      -0.31                -0.26                  1.00
```

## Voxels

- Spearman sur les voxels des zones gardées : IG / gradient × entrée 0.98, IG / |d| des données -0.05
- voxels dans le top 5 % des trois sources : 15183 (18% du top IG)
- zones qui en contiennent le plus : hippocampus_G (3626), hippocampus_D (3357), planum_polare_G (936), parahippocampal_gyrus_anterior_division_G (821), heschl_s_gyrus_includes_h1_and_h2_D (783), planum_polare_D (603), amygdala_D (569), amygdala_G (500), lateral_ventricle_G (447), temporal_fusiform_cortex_posterior_division_G (440)
- contrôle modèle aléatoire : Spearman IG vrai / IG aléatoire = 0.51 (proche de 1 = carte qui ne dépend pas du modèle)
