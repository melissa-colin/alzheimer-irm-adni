# Explicabilité du run `v1` : consensus entre méthodes

Top 15 par méthode ; zone sûre si dans le top d'au moins 75% des 8 méthodes de décision (attention_brute, attention_rollout, attention_gradient, occlusion, ig_features, permutation, voxels_ig, voxels_gradxentree).

## Zones sûres

- hippocampus_G : 8/8 méthodes, rang moyen 1.5, rang données 3
- parahippocampal_gyrus_anterior_division_G : 8/8 méthodes, rang moyen 1.9, rang données 10
- amygdala_G : 8/8 méthodes, rang moyen 3.2, rang données 14
- hippocampus_D : 8/8 méthodes, rang moyen 4.6, rang données 4
- planum_polare_G : 8/8 méthodes, rang moyen 6.5, rang données 5
- planum_polare_D : 8/8 méthodes, rang moyen 10.1, rang données 15
- amygdala_D : 8/8 méthodes, rang moyen 11.1, rang données 18
- temporal_fusiform_cortex_posterior_division_G : 7/8 méthodes, rang moyen 8.8, rang données 23
- temporal_occipital_fusiform_cortex_D : 7/8 méthodes, rang moyen 11.1, rang données 17
- superior_temporal_gyrus_posterior_division_G : 7/8 méthodes, rang moyen 12.5, rang données 33
- parahippocampal_gyrus_anterior_division_D : 7/8 méthodes, rang moyen 18.5, rang données 12
- heschl_s_gyrus_includes_h1_and_h2_D : 7/8 méthodes, rang moyen 19.8, rang données 11

## Zones discutées (top N d'au moins 25 % des méthodes)

- juxtapositional_lobule_cortex_formerly_supplementary_motor_cortex_D : 5/8 méthodes (occlusion, ig_features, permutation, voxels_ig, voxels_gradxentree)
- temporal_occipital_fusiform_cortex_G : 5/8 méthodes (attention_rollout, occlusion, ig_features, voxels_ig, voxels_gradxentree)
- caudate_G : 3/8 méthodes (attention_brute, occlusion, ig_features)
- cingulate_gyrus_posterior_division_D : 2/8 méthodes (attention_rollout, permutation)
- lingual_gyrus_G : 2/8 méthodes (attention_gradient, permutation)
- lateral_ventricle_D : 2/8 méthodes (attention_brute, attention_gradient)
- superior_temporal_gyrus_posterior_division_D : 2/8 méthodes (permutation, voxels_ig)
- caudate_D : 2/8 méthodes (attention_brute, attention_rollout)

## Accord entre méthodes (Spearman sur les 24 zones gardées)

```
                      attention_brute  attention_rollout  attention_gradient  occlusion  ig_features  permutation  voxels_ig  voxels_gradxentree  donnees_d  selection_frequence  selection_gradxpoids
attention_brute                  1.00               0.89                0.81       0.81         0.80         0.61       0.76                0.71       0.57                 0.49                  0.76
attention_rollout                0.89               1.00                0.67       0.94         0.93         0.56       0.91                0.87       0.35                 0.24                  0.90
attention_gradient               0.81               0.67                1.00       0.65         0.63         0.58       0.59                0.57       0.43                 0.30                  0.65
occlusion                        0.81               0.94                0.65       1.00         0.99         0.53       0.98                0.94       0.23                 0.04                  0.90
ig_features                      0.80               0.93                0.63       0.99         1.00         0.52       0.97                0.93       0.23                 0.02                  0.90
permutation                      0.61               0.56                0.58       0.53         0.52         1.00       0.51                0.41       0.24                 0.24                  0.59
voxels_ig                        0.76               0.91                0.59       0.98         0.97         0.51       1.00                0.98       0.10                -0.03                  0.89
voxels_gradxentree               0.71               0.87                0.57       0.94         0.93         0.41       0.98                1.00       0.01                -0.12                  0.84
donnees_d                        0.57               0.35                0.43       0.23         0.23         0.24       0.10                0.01       1.00                 0.81                  0.18
selection_frequence              0.49               0.24                0.30       0.04         0.02         0.24      -0.03               -0.12       0.81                 1.00                  0.03
selection_gradxpoids             0.76               0.90                0.65       0.90         0.90         0.59       0.89                0.84       0.18                 0.03                  1.00
```

## Voxels

- Spearman sur les voxels des zones gardées : IG / gradient × entrée 0.98, IG / |d| des données 0.09
- voxels dans le top 5 % des trois sources : 17811 (22% du top IG)
- zones qui en contiennent le plus : hippocampus_G (3832), hippocampus_D (3598), parahippocampal_gyrus_anterior_division_G (2072), parahippocampal_gyrus_anterior_division_D (1374), planum_polare_G (979), amygdala_G (708), heschl_s_gyrus_includes_h1_and_h2_D (652), temporal_pole_G (608), amygdala_D (553), lateral_ventricle_G (466)
- contrôle modèle aléatoire : Spearman IG vrai / IG aléatoire = 0.63 (proche de 1 = carte qui ne dépend pas du modèle)
