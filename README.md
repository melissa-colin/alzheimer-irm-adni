# Détection d'Alzheimer sur IRM 3D (ADNI)

Projet de vision par ordinateur, ENSEIRB-MATMECA 2026-2027, sujet 2.6.
Mélissa Colin, Manal El Abboudi, Aïche Kane, Noé Offredo. Résultats et analyse : `rapport.pdf`.

## Utilisation

Testé avec Python 3.12 (versions dans `requirements.txt`). Les IRM ADNI et les poids ne sont
pas fournis (accord d'utilisation ADNI) : décompresser l'archive ADNI du cours dans
`data/raw/adni/`, puis :

```bash
pip install -r requirements.txt
python -m preprocess                                     # IRM brutes -> data/ (environ 1 h)
# 1) CNN des zones seul, puis modèle en deux temps (CNN gelé) -> runs/cn_ad_deux_temps/ (environ 1 h sur GPU)
python train.py --nom cn_ad_deux_temps --tache CN_AD
# 2) modèle final : tout ajusté ensemble en partant de ce CNN -> runs/cn_ad/ (environ 15 min)
python train.py --nom cn_ad --tache CN_AD --cnn cn_ad_deux_temps --bout-en-bout ajuste --k 16
# pareil pour les 4 stades, avec le CNN resnet_bn
python train.py --nom stades_deux_temps --tache ordinal --archi resnet_bn
python train.py --nom stades --tache ordinal --cnn stades_deux_temps --archi resnet_bn --bout-en-bout ajuste
python eval.py --nom cn_ad                                # résultats sur le test, et du CNN seul -> runs/cn_ad/resultats.md
python eval.py --nom cn_ad --expliquer                    # + explicabilité sur tout le test et consensus
python run.py --nom cn_ad --sujet 002_S_0295              # prédiction pour un sujet du dataset
python run.py --nom cn_ad --irm irm.nii.gz --masque masque.nii.gz --age 74 --sexe 1 --expliquer   # IRM quelconque + PDF
```

| Commande | Option | Effet |
|---|---|---|
| `train.py` | `--tache CN_AD\|ordinal` | binaire, ou 4 classes ordonnées CN < sMCI < pMCI < AD |
| `train.py` | `--archi origine\|resnet_bn` | CNN des zones (défaut `origine`) |
| `train.py` | `--cnn nom --sans-cnn` | reprendre un CNN déjà entraîné, ne réentraîner que le reste (1 min 30) |
| `train.py` | `--graine` | graine du CNN et des têtes |
| `train.py` | `--k` | nombre de zones gardées par le sélecteur (défaut 24) |
| `train.py` | `--score donnees\|grading` | score des zones : cartes de différence, ou AUC de chaque zone seule d'après le CNN |
| `train.py` | `--selecteur apriori\|libre` | sélecteur initialisé par le score, ou sans a priori |
| `train.py` | `--exclure z1,z2,...` | zones interdites au modèle (test fort) |
| `train.py` | `--ablation sans_transformer\|toutes_zones` | moyenne des k tokens au lieu du transformer, ou les 113 zones sans top-k |
| `train.py` | `--bout-en-bout ajuste\|zero` | CNN entraîné avec le reste (seules les k zones gardées passent dans le CNN) : ajusté depuis `--cnn`, ou depuis zéro |
| `eval.py` | `--nom r1 r2 ... --sortie ens` | ensemble de plusieurs runs, résultats dans `runs/ens/` |
| `eval.py` | `--expliquer [val]` | explicabilité de groupe sur le test, ou sur la validation (avec le grading et les zones du test fort) |
| `run.py` | `--expliquer` | PDF d'explication pour l'IRM |

Les options d'un run sont gardées dans `runs/<nom>/config.json`, `eval.py` et `run.py` les
reprennent seules. Le GPU se choisit avec `CUDA_VISIBLE_DEVICES`.

Expériences du rapport (runs dans `runs/experiences/`, chaque `train.py` suivi de
`python eval.py --nom <même nom>`). Les variantes en deux temps reprennent le CNN de
`cn_ad_deux_temps` (`--cnn cn_ad_deux_temps --sans-cnn`) ; pareil pour `stades` :

```bash
# graines (pareil pour stades) et ensemble des 5
for g in 1 2 3 4; do python train.py --nom experiences/cn_ad_graine$g --tache CN_AD --cnn cn_ad_deux_temps --bout-en-bout ajuste --k 16 --graine $g; done
python eval.py --nom cn_ad experiences/cn_ad_graine{1,2,3,4} --sortie cn_ad_ensemble
# ablations en deux temps : sans transformer, toutes les zones, k, sélecteur, CNN
python train.py --nom experiences/cn_ad_sans_transformer --tache CN_AD --cnn cn_ad_deux_temps --sans-cnn --ablation sans_transformer
python train.py --nom experiences/cn_ad_toutes_zones --tache CN_AD --cnn cn_ad_deux_temps --sans-cnn --ablation toutes_zones
python train.py --nom experiences/cn_ad_k8 --tache CN_AD --cnn cn_ad_deux_temps --sans-cnn --k 8          # aussi 16, 48
python train.py --nom experiences/cn_ad_grading --tache CN_AD --cnn cn_ad_deux_temps --sans-cnn --score grading
python train.py --nom experiences/cn_ad_libre --tache CN_AD --cnn cn_ad_deux_temps --sans-cnn --selecteur libre
python train.py --nom experiences/cn_ad_resnet --tache CN_AD --archi resnet_bn
python train.py --nom experiences/cn_ad_cnn2 --tache CN_AD --graine 101                                  # autre graine du CNN
python train.py --nom experiences/cn_ad_zero --tache CN_AD --bout-en-bout zero                           # tout depuis zéro
# test fort : zones sûres trouvées sur la validation, hasard, cartes de différence
python eval.py --nom cn_ad --expliquer val       # -> runs/cn_ad/explicabilite_val/zones_test_fort.txt
python train.py --nom experiences/cn_ad_sans_sures_val --tache CN_AD --cnn cn_ad_deux_temps --bout-en-bout ajuste --k 16 --exclure <zones>
```

## Architecture

```
IRM    -> 113 zones Harvard-Oxford -> CNN 3D partagé -> sélecteur (top k)  -> transformer -> 2 têtes
          (cubes 40³)                 (1 vecteur/zone)  (poids par patient)   (CLS, 2 couches)  sans / avec âge+sexe
```

**Prétraitement** (`preprocess/`, un fichier par étape, sorties dans `data/`) :
1. `volumes.py` : crâne retiré avec le masque, recadrage 160×200×168, z-score ;
2. `zones.py` : les 113 zones de l'atlas Harvard-Oxford probabiliste (voxels ≥ 5 %, gauche
   et droite séparées, ventricules élargis au liquide qui les entoure chez nos sujets âgés) ;
3. `cartes.py` : d de Cohen CN/AD et sMCI/pMCI par voxel, corrigé de l'âge (train du pli) ;
4. `scores.py` : score de pertinence de chaque zone tiré de ces cartes (train du pli) ;
5. `mesures.py` : par sujet et par zone, intensité, part de liquide (LCR, le liquide dans et autour du cerveau), part de cerveau.

**Modèle** (`model/`) :
- `cnn.py` : un CNN 3D partagé encode chaque zone (IRM dans la zone + probabilité de la zone)
  en un vecteur de 128. Il est entraîné pli par pli, chaque zone prédisant seule la classe.
  `origine` : 4 étages de 2 convolutions 3³ + BatchNorm ; `resnet_bn` : blocs résiduels,
  contexte autour de la zone, zones droites en miroir ;
- `selection.py` : un MLP donne à chaque zone un poids de 0 à 1 selon son score et les mesures
  du patient. Au départ le poids ne dépend que du score ; le MLP apprend à le corriger ;
- `transformer.py` : garde les k zones de plus fort poids (16 en CN/AD, 24 en 4 stades) ; token = vecteur × poids +
  embedding de la zone ; token CLS, 2 couches, 4 têtes ;
- `tetes.py` : deux têtes entraînées ensemble, sans et avec âge/sexe. Binaire : un logit.
  Ordinal : un score de gravité et 3 seuils ordonnés (style CORAL) ;
- `entrainement.py` : entraînement par pli, modèle choisi sur la validation ;
- `evaluation.py` : seul code qui lit le test, ensemble des 5 plis, IC 95 % par bootstrap.
  Il évalue aussi le CNN seul (moyenne des prédictions des zones) : c'est l'ablation qui
  mesure ce qu'apportent le sélecteur et le transformer ;
- `prediction.py` : prédiction sur une IRM quelconque (moyenne des 5 plis).

L'entraînement se fait en deux étapes. Le CNN est d'abord entraîné seul, chaque zone prédisant
la classe ; par défaut, le reste est ensuite entraîné sur ses vecteurs, CNN gelé (« deux temps »).
Les modèles finaux utilisent `--bout-en-bout ajuste` : le sélecteur, le transformer et les têtes
sont entraînés en même temps que le CNN, qui repart de ses poids. C'est possible parce que le
sélecteur choisit les zones sans le CNN, donc seules les k zones gardées passent dans le CNN.

Pas de fuite : tout ce qui utilise les labels (cartes, scores, normalisations, CNN) est
calculé sur le train de chaque pli du découpage commun `data/split/split_adni.txt`.

**Explicabilité** (`explicabilite/`) : 10 méthodes post hoc, au moins une par partie du
modèle (fréquence et gradient du sélecteur ; attention brute, rollout, attention × gradient ;
occlusion, Integrated Gradients et permutation sur les vecteurs des zones ; Integrated
Gradients et gradient × entrée jusqu'au voxel), plus un modèle réinitialisé comme test de
cohérence. Une zone est « sûre » si au moins 75 % des méthodes la placent dans la première moitié des k zones gardées.
Le consensus est comparé au grading, une explication ante hoc : l'AUC de validation de
chaque zone seule, d'après la tête par zone du CNN. Pour le test fort, on réentraîne sans
les zones sûres puis sans des zones tirées au hasard (`zones_test_fort.txt`).
`groupe.py` fait le consensus sur tout le test, `sujet.py` le PDF d'un sujet, `figures.py`
les cartes.

**Brancher un autre CNN** : écrire `data/features/<nom>/features_pli{0..4,tous}.npz` avec
les clés `features` (817 × K × 128), `index` (colonne `index` de
`data/preprocessed/sujets.csv`), `zones` (noms des K zones) et `presente` (817 × K), puis
`python train.py --cnn <nom> --sans-cnn`.
