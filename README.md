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
python train.py --nom cn_ad --tache CN_AD                 # modèle CN/AD -> runs/cn_ad/ (environ 1 h 30 sur GPU)
python train.py --nom stades --tache ordinal              # modèle 4 stades -> runs/stades/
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
| `train.py` | `--ablation sans_transformer\|toutes_zones` | moyenne des 24 tokens au lieu du transformer, ou les 113 zones sans top-k |
| `train.py` | `--bout-en-bout ajuste\|zero` | CNN entraîné avec le reste (seules les 24 zones gardées passent dans le CNN) : ajusté depuis `--cnn`, ou depuis zéro |
| `eval.py` | `--nom r1 r2 ... --sortie ens` | ensemble de plusieurs runs, résultats dans `runs/ens/` |
| `eval.py` | `--expliquer [val]` | explicabilité de groupe sur le test, ou sur la validation (avec le grading et les zones du test fort) |
| `run.py` | `--expliquer` | PDF d'explication pour l'IRM |

Les options d'un run sont gardées dans `runs/<nom>/config.json`, `eval.py` et `run.py` les
reprennent seules. Le GPU se choisit avec `CUDA_VISIBLE_DEVICES`.

Expériences du rapport (runs dans `runs/experiences/`, chaque `train.py` suivi de
`python eval.py --nom <même nom>`) :

```bash
# graines des têtes et ensemble (pareil pour stades)
for g in 1 2 3 4; do python train.py --nom experiences/cn_ad_graine$g --tache CN_AD --cnn cn_ad --sans-cnn --graine $g; done
python eval.py --nom cn_ad experiences/cn_ad_graine{1,2,3,4} --sortie cn_ad_ensemble
# CNN resnet_bn, autres graines du CNN, sélecteur
python train.py --nom experiences/cn_ad_resnet --tache CN_AD --cnn cn_ad_resnet --archi resnet_bn
python train.py --nom experiences/cn_ad_cnn2 --tache CN_AD --cnn cn_ad_cnn2 --graine 101
python train.py --nom experiences/cn_ad_grading --tache CN_AD --cnn cn_ad --sans-cnn --score grading
python train.py --nom experiences/cn_ad_libre --tache CN_AD --cnn cn_ad --sans-cnn --selecteur libre
# ablations (le CNN seul est déjà dans chaque resultats.md ; pareil pour stades, 4 graines de plus)
python train.py --nom experiences/cn_ad_sans_transformer --tache CN_AD --cnn cn_ad --sans-cnn --ablation sans_transformer
python train.py --nom experiences/cn_ad_toutes_zones --tache CN_AD --cnn cn_ad --sans-cnn --ablation toutes_zones
python train.py --nom experiences/cn_ad_ajuste --tache CN_AD --cnn cn_ad --bout-en-bout ajuste   # CNN ajusté avec le reste
python train.py --nom experiences/cn_ad_zero --tache CN_AD --bout-en-bout zero                   # tout depuis zéro
# test fort : zones sûres trouvées sur la validation, et 3 tirages au hasard
python eval.py --nom cn_ad --expliquer val       # -> runs/cn_ad/explicabilite_val/zones_test_fort.txt
python train.py --nom experiences/cn_ad_sans_sures_val --tache CN_AD --cnn cn_ad --sans-cnn --exclure <zones>
```

## Architecture

```
IRM    -> 113 zones Harvard-Oxford -> CNN 3D partagé -> sélecteur (top 24) -> transformer -> 2 têtes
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
- `transformer.py` : garde les 24 zones de plus fort poids ; token = vecteur × poids +
  embedding de la zone ; token CLS, 2 couches, 4 têtes ;
- `tetes.py` : deux têtes entraînées ensemble, sans et avec âge/sexe. Binaire : un logit.
  Ordinal : un score de gravité et 3 seuils ordonnés (style CORAL) ;
- `entrainement.py` : entraînement par pli, modèle choisi sur la validation ;
- `evaluation.py` : seul code qui lit le test, ensemble des 5 plis, IC 95 % par bootstrap.
  Il évalue aussi le CNN seul (moyenne des prédictions des zones) : c'est l'ablation qui
  mesure ce qu'apportent le sélecteur et le transformer ;
- `prediction.py` : prédiction sur une IRM quelconque (moyenne des 5 plis).

Par défaut l'entraînement se fait en deux temps : le CNN d'abord, chaque zone prédisant la
classe, puis le reste sur ses vecteurs, CNN gelé. `--bout-en-bout` entraîne tout ensemble ;
c'est possible parce que le sélecteur choisit les zones sans le CNN, donc seules les 24 zones
gardées passent dans le CNN.

Pas de fuite : tout ce qui utilise les labels (cartes, scores, normalisations, CNN) est
calculé sur le train de chaque pli du découpage commun `data/split/split_adni.txt`.

**Explicabilité** (`explicabilite/`) : 10 méthodes post hoc, au moins une par partie du
modèle (fréquence et gradient du sélecteur ; attention brute, rollout, attention × gradient ;
occlusion, Integrated Gradients et permutation sur les vecteurs des zones ; Integrated
Gradients et gradient × entrée jusqu'au voxel), plus un modèle réinitialisé comme test de
cohérence. Une zone est « sûre » si au moins 75 % des méthodes la mettent dans leur top 15.
Le consensus est comparé au grading, une explication ante hoc : l'AUC de validation de
chaque zone seule, d'après la tête par zone du CNN. Pour le test fort, on réentraîne sans
les zones sûres puis sans des zones tirées au hasard (`zones_test_fort.txt`).
`groupe.py` fait le consensus sur tout le test, `sujet.py` le PDF d'un sujet, `figures.py`
les cartes.

**Brancher un autre CNN** : écrire `data/features/<nom>/features_pli{0..4,tous}.npz` avec
les clés `features` (817 × K × 128), `index` (colonne `index` de
`data/preprocessed/sujets.csv`), `zones` (noms des K zones) et `presente` (817 × K), puis
`python train.py --cnn <nom> --sans-cnn`.
