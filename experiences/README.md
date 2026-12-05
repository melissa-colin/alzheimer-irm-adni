# Expériences

Les résultats de toutes les expériences du rapport sont déjà dans `experiences/bilan.md` et
`runs/*/resultats.md` : il n'est pas nécessaire de relancer quoi que ce soit pour les lire.

Pour tout refaire (environ 15 h de GPU sur une RTX 6000 Ada), voici les commandes, à taper
depuis la racine du dépôt après le prétraitement (`python -m preprocess`). Chaque `train.py`
est suivi de `python eval.py --nom <même nom>`. `--sans-cnn` réutilise le CNN déjà entraîné
et ne refait que le sélecteur, le transformer et les têtes (environ 1 min 30).

## 1. Modèles principaux et graines

```bash
python train.py --nom v1 --tache CN_AD --cnn notre_cnn            # CNN origine + têtes, graine 42
python train.py --nom o4_zero --tache ordinal --cnn cnn_ord
for g in 1 2 3 4; do                                               # 4 graines de têtes de plus
  python train.py --nom v1_g$g --tache CN_AD --cnn notre_cnn --sans-cnn --graine $g
  python train.py --nom o4_g$g --tache ordinal --cnn cnn_ord --sans-cnn --graine $g
done
python eval.py --nom v1 v1_g1 v1_g2 v1_g3 v1_g4 --sortie v1_ens5   # ensemble des 5 graines
python eval.py --nom o4_zero o4_g1 o4_g2 o4_g3 o4_g4 --sortie o4_ens5
```

## 2. CNN `resnet_bn` (PR #1)

Mêmes commandes avec `--archi resnet_bn` : runs `rn_g42` et `rn_g1..4` (CN/AD, CNN
`cnn_resnet_bn`), `o5_g42` et `o5_g1..4` (ordinal, CNN `cnn_ord_resnet`), et leurs ensembles.

## 3. Variance du CNN lui-même

Chaque architecture réentraînée en CN/AD avec deux autres graines de CNN, puis 4 graines de
têtes de plus pour chacune :

```bash
python train.py --nom cg_origine_s1 --tache CN_AD --cnn cnn_origine_s1 --archi origine --graine 101
python train.py --nom cg_origine_s1_g1 --tache CN_AD --cnn cnn_origine_s1 --sans-cnn --graine 1   # ... g4
```

Même chose pour `s2` (graine 102) et pour `--archi resnet_bn` (runs `cg_resnet_bn_*`).

## 4. Sélecteur

```bash
python train.py --nom v1_grading_g42 --tache CN_AD --cnn notre_cnn --sans-cnn --score grading
python train.py --nom v1_libre_g42 --tache CN_AD --cnn notre_cnn --sans-cnn --selecteur libre
```

`--score grading` : le score des zones vient de l'AUC de chaque zone seule d'après le CNN
(train du pli) ; `--selecteur libre` : pas de terme a priori. Même chose avec 4 graines de
plus et pour `o4` (runs `o4_grading_*`, `o4_libre_*`).

## 5. Explicabilité de groupe et grading par zone

```bash
python eval.py --nom v1 --expliquer                   # sur le test -> runs/v1/explicabilite/
python eval.py --nom v1 --expliquer val               # sur la validation -> runs/v1/explicabilite_val/
python experiences/grading_zones.py v1                # AUC de chaque zone seule (ante hoc)
```

Même chose pour `o4_zero`.

## 6. Test fort

`zones_test_fort.py` donne les zones sûres du consensus et trois tirages au hasard de même
taille parmi les zones utilisées ; on réentraîne sans elles (`--exclure`) :

```bash
python experiences/zones_test_fort.py v1 explicabilite_val      # affiche : sures <zones>, hasard0 <zones>, ...
python train.py --nom v1_val_sans_sures_g42 --tache CN_AD --cnn notre_cnn --sans-cnn --exclure <zones>
```

Pour chaque cas (`sures`, `hasard0..2`), graines 42, 1 et 2. Même chose avec les zones
trouvées sur le test (`explicabilite`, runs `v1_sans_*`) et pour `o4_zero`.

## Bilan

```bash
python experiences/bilan.py      # -> experiences/bilan.md (moyenne ± écart-type sur les graines)
```
