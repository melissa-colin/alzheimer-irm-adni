# Expériences

Les résultats de toutes les expériences du rapport sont déjà dans `experiences/bilan.md` et
`runs/*/resultats.md` : rien à relancer pour les lire.

Noms des runs : `cn_ad` = modèle CN/AD, `stades` = modèle 4 stades (CN < sMCI < pMCI < AD),
avec le CNN `origine` et la graine 42. Les modèles finaux sont à la racine de `runs/`, les
expériences dans `runs/experiences/`. Le CNN d'un run est rangé dans `data/features/<nom>/` ;
`--sans-cnn --cnn <nom>` le réutilise et ne réentraîne que le reste (environ 1 min 30).

Pour tout refaire (environ 15 h de GPU sur une RTX 6000 Ada), depuis la racine du dépôt, après
`python -m preprocess`. Chaque `train.py` est suivi de `python eval.py --nom <même nom>`.

## 1. Modèles finaux et graines

```bash
python train.py --nom cn_ad --tache CN_AD
python train.py --nom stades --tache ordinal
for g in 1 2 3 4; do
  python train.py --nom experiences/cn_ad_graine$g --tache CN_AD --cnn cn_ad --sans-cnn --graine $g
  python train.py --nom experiences/stades_graine$g --tache ordinal --cnn stades --sans-cnn --graine $g
done
python eval.py --nom cn_ad experiences/cn_ad_graine{1,2,3,4} --sortie cn_ad_ensemble
python eval.py --nom stades experiences/stades_graine{1,2,3,4} --sortie stades_ensemble
```

## 2. CNN `resnet_bn` (PR #1)

```bash
python train.py --nom experiences/cn_ad_resnet --tache CN_AD --cnn cn_ad_resnet --archi resnet_bn
python train.py --nom experiences/stades_resnet --tache ordinal --cnn stades_resnet --archi resnet_bn
```

Puis 4 graines de têtes et l'ensemble, comme en 1 (`experiences/cn_ad_resnet_graine1..4`,
`experiences/cn_ad_resnet_ensemble`, idem `stades_resnet`).

## 3. Variance du CNN lui-même

Chaque architecture réentraînée en CN/AD avec deux autres graines de CNN, puis 4 graines de
têtes pour chacune :

```bash
python train.py --nom experiences/cn_ad_cnn2 --tache CN_AD --cnn cn_ad_cnn2 --graine 101
python train.py --nom experiences/cn_ad_cnn2_graine1 --tache CN_AD --cnn cn_ad_cnn2 --sans-cnn --graine 1   # ... 4
```

Même chose pour `cn_ad_cnn3` (graine 102) et pour `--archi resnet_bn` (`cn_ad_resnet_cnn2`, `cn_ad_resnet_cnn3`).

## 4. Sélecteur

```bash
python train.py --nom experiences/cn_ad_grading --tache CN_AD --cnn cn_ad --sans-cnn --score grading
python train.py --nom experiences/cn_ad_libre --tache CN_AD --cnn cn_ad --sans-cnn --selecteur libre
```

`--score grading` : le score des zones vient de l'AUC de chaque zone seule d'après le CNN
(train du pli) ; `--selecteur libre` : pas de terme a priori. Puis 4 graines et l'ensemble, et
la même chose pour `stades` (`experiences/stades_grading`, `experiences/stades_libre`).

## 5. Explicabilité de groupe et grading par zone

```bash
python eval.py --nom cn_ad --expliquer                # sur le test -> runs/cn_ad/explicabilite/
python eval.py --nom cn_ad --expliquer val            # sur la validation -> runs/cn_ad/explicabilite_val/
python experiences/grading_zones.py cn_ad             # AUC de chaque zone seule (ante hoc)
```

Même chose pour `stades`.

## 6. Test fort

`zones_test_fort.py` donne les zones sûres du consensus et trois tirages au hasard de même
taille parmi les zones utilisées ; on réentraîne sans elles (`--exclure`) :

```bash
python experiences/zones_test_fort.py cn_ad explicabilite_val    # affiche : sures <zones>, hasard0 <zones>, ...
python train.py --nom experiences/cn_ad_sans_sures_val --tache CN_AD --cnn cn_ad --sans-cnn --exclure <zones>
```

Pour chaque cas (`sures`, `hasard0..2`), graines 42, 1 et 2 (`..._val_graine1`, `..._val_graine2`).
Avec les zones trouvées sur le test (`explicabilite`) : une graine, runs `experiences/cn_ad_sans_<cas>`.
Même chose pour `stades`.

## Bilan

```bash
python experiences/bilan.py      # -> experiences/bilan.md (moyenne ± écart-type sur les graines)
```
