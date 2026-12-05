# Détection d'Alzheimer sur IRM 3D (ADNI)

Projet de vision par ordinateur, I3 option IA, ENSEIRB-MATMECA (2026-2027), sujet 2.6.
Mélissa Colin, Manal El Abboudi, Aïche Kane, Noé Offredo.

Détecter les stades de la maladie d'Alzheimer (CN, sMCI, pMCI, AD) à partir d'IRM T1 3D,
puis expliquer quelles régions du cerveau pèsent dans la décision. Le cerveau est découpé
en 113 zones anatomiques (atlas Harvard-Oxford) ; un CNN 3D partagé encode chaque zone,
un sélecteur garde les 24 zones les plus utiles pour chaque patient, un transformer les
combine, et deux têtes (sans / avec âge et sexe) donnent la prédiction, binaire (CN/AD) ou
ordinale (CN < sMCI < pMCI < AD).

## Contenu de l'archive

| Chemin | Contenu |
|---|---|
| `rapport.pdf` | Le rapport (8 pages + annexes) |
| `train.py`, `eval.py`, `run.py` | Les commandes : entraîner ; évaluer et expliquer sur le test ; prédire et expliquer pour une IRM |
| `config.py`, `donnees.py` | Chemins et constantes ; sujets d'un pli, préparation d'une IRM, mesures et découpe des zones |
| `preprocess/` | Le prétraitement, un fichier par étape |
| `model/` | Le modèle : CNN des zones, sélecteur, transformer, têtes, entraînement, évaluation, prédiction |
| `explicabilite/` | Les méthodes d'explicabilité, le rapport PDF d'un sujet, l'analyse de groupe et le consensus |
| `experiences/` | Scripts des expériences complémentaires et leur bilan `bilan.md` |
| `runs/*/resultats.md`, `data/runs/` | Résultats chiffrés des runs (sans les poids) |
| `data/split/split_adni.txt` | Le découpage commun train / val / test, par sujet |

Les sources LaTeX du rapport et les slides sont dans le dépôt GitHub (`docs/`), pas dans l'archive.

## Données et poids (non inclus)

Les IRM ADNI sont soumises à un accord d'utilisation : on ne les redistribue pas, ni les
IRM ni ce qui en est dérivé. Rien de `data/` n'est suivi par git, sauf `split/` et `runs/`.
Les poids des modèles ne sont pas inclus non plus (taille et données dérivées d'ADNI) ; ils
se refont avec `train.py` (environ 1 h 30 pour le CNN des zones et 10 min pour le reste, sur
une RTX 6000 Ada). Avec les poids, `run.py` prédit en quelques secondes sur CPU.

Placer l'archive fournie dans `data/raw/` et la décompresser dans `data/raw/adni/` :

- 817 sujets ADNI-1, IRM 1,5 T, une seule IRM par sujet, avec son masque du cerveau ;
- IRM déjà prétraitées par le fournisseur : débruitage, normalisation d'intensité, recalage
  affine dans l'espace MNI, 181 × 217 × 181 voxels de 1 mm (RAS). Le crâne est encore
  présent : l'étape 1 le retire avec le masque ;
- `list_standardized_tongtong_2017.csv`, sans en-tête, 11 colonnes : sujet, identifiant
  court, âge, sexe (0 = F, 1 = M), groupe (CN, MCI, AD), conversion (-1 = CN/AD, 3 = pMCI,
  4 = sMCI, 5 = inconnue), MMSE, RAVLT, FAQ, ADAS-11, ADAS-11 encore. Les colonnes 10 et 11
  sont identiques ; CDR-SB et ADAS-13, annoncés dans le README fourni, sont absents.
  Codes « manquant » : -1 et -4.

| Groupe | CN | AD | sMCI | pMCI | MCI à évolution inconnue |
|---|---|---|---|---|---|
| Sujets | 228 | 191 | 129 | 171 | 98 |

Les scores cognitifs (MMSE, ADAS…) ne servent pas d'entrée au modèle : le diagnostic est en
partie défini par eux.

`data/split/split_adni.txt` découpe les 817 sujets : train 522, val 131 (pli 0), test 164,
stratifié par groupe, graine 42. Le train + val est coupé en 5 plis pour la validation
croisée. Les explications sont en tête du fichier.

## Utilisation

Testé avec Python 3.12 (versions dans `requirements.txt`).

```bash
pip install -r requirements.txt
python -m preprocess                                     # IRM brutes -> data/ (environ 1 h)
python train.py --nom cn_ad --tache CN_AD                 # modèle CN/AD -> runs/cn_ad/
python train.py --nom stades --tache ordinal              # modèle 4 stades -> runs/stades/
python eval.py --nom cn_ad                                # résultats sur le test -> runs/cn_ad/resultats.md
python eval.py --nom cn_ad --expliquer                    # + explicabilité sur tout le test et consensus
python run.py --nom cn_ad --sujet 002_S_0295              # prédiction pour un sujet du dataset
python run.py --nom cn_ad --irm t1.nii.gz --masque masque.nii.gz --age 74 --sexe 1 --expliquer   # IRM quelconque + PDF
```

Modèles finaux, à la racine de `runs/` : `cn_ad` (CN contre AD) et `stades` (4 stades
ordonnés), avec le CNN `origine` et la graine 42, et `cn_ad_ensemble` / `stades_ensemble`
(ensemble de 5 graines). Les runs des expériences sont dans `runs/experiences/`.

| Commande | Option | Effet |
|---|---|---|
| `train.py` | `--tache CN_AD\|ordinal` | binaire, ou 4 classes ordonnées |
| `train.py` | `--archi origine\|resnet_bn` | CNN des zones (défaut `origine`) |
| `train.py` | `--cnn nom --sans-cnn` | garder le CNN déjà entraîné `data/features/nom/`, ne réentraîner que le reste (1 min 30) |
| `train.py` | `--graine` | graine du CNN et des têtes |
| `train.py` | `--score donnees\|grading` | score de pertinence des zones : cartes de différence, ou AUC de chaque zone seule d'après le CNN (train du pli) |
| `train.py` | `--selecteur apriori\|libre` | sélecteur initialisé par le score, ou MLP seul sans a priori |
| `train.py` | `--exclure z1,z2,...` | zones interdites au modèle (test fort : réentraîner sans elles) |
| `eval.py` | `--nom r1 r2 ... --sortie ens` | ensemble de plusieurs runs (graines), résultats dans `runs/ens/` |
| `eval.py` | `--expliquer [val]` | explicabilité de groupe sur le test, ou sur la validation (chaque modèle de pli explique son pli) |
| `run.py` | `--expliquer` | PDF d'explication pour l'IRM (environ 40 s sur GPU) |

Les options du run sont gardées dans `runs/<nom>/config.json` : `run.py` et `eval.py` les
reprennent seules. Le GPU se choisit avec `CUDA_VISIBLE_DEVICES`. Un run contient
`config.json`, les modèles et journaux par pli, `predictions_pli<k>.json`, `resultats.json`
et `resultats.md`.

## Prétraitement (`preprocess/`)

Un fichier par étape. Chaque étape lit les sorties des précédentes et écrit dans `data/`.
`python -m preprocess cartes scores` ne relance que certaines étapes.

| Étape | Utilise les labels ? | Sortie |
|---|---|---|
| 1. `volumes.py` : crâne retiré, recadrage 160×200×168, z-score, 8 bits | non | `data/preprocessed/volumes.npy`, `sujets.csv` |
| 2. `zones.py` : toutes les régions Harvard-Oxford, probabilité 0..1 par voxel | non | `data/zones/` |
| 3. `cartes.py` : d de Cohen CN/AD et sMCI/pMCI par voxel, corrigé de l'âge | oui, train du pli seul | `data/cartes/d_<tache>_pli<k>.npy` |
| 4. `scores.py` : score de pertinence 0..1 de chaque zone + score littérature | oui, train du pli seul | `data/scores/zones_scores.csv` |
| 5. `mesures.py` : par sujet et par zone, intensité, part de LCR, part de cerveau | non | `data/mesures/mesures_zones.csv` |

`<k>` vaut `0` à `4` (validation croisée) ou `tous` (train + val, pour le modèle final).

Choix :
- Atlas Harvard-Oxford probabiliste (FSL). La version « probabilité maximale à 25 % »
  donnait des zones deux fois trop petites ; on garde les voxels de probabilité ≥ 5 %, avec
  leur probabilité comme valeur. L'atlas cortical ne sépare pas gauche et droite : on coupe
  par le signe de x. On ne garde que la plus grande partie connexe de chaque zone.
- Ventricules : l'atlas vient d'adultes jeunes, nos sujets ont 75 ans en moyenne. On ajoute
  les voxels voisins qui sont du LCR chez au moins 30 % des 817 sujets (sans labels) : la
  zone couvre alors 65 à 68 % du LCR ventriculaire voisin, contre 41 à 49 % avant.
- Âge : le vieillissement atrophie aussi le cerveau. Les cartes de différence retirent
  l'effet de l'âge estimé sur les CN (ou sMCI).
- Un score mesure une différence à l'endroit de la zone dans l'atlas, pas forcément
  l'atrophie de cette structure : en CN/AD le noyau caudé sort en tête parce qu'il borde
  les ventricules, qui s'élargissent chez les AD (le recalage n'est qu'affine).

## Modèle (`model/`)

| Fichier | Rôle |
|---|---|
| `cnn.py` | CNN 3D partagé : chaque zone -> un vecteur de 128, entraîné pli par pli (chaque zone prédit seule la classe). Écrit `data/features/<cnn>/` |
| `selection.py` | MLP qui donne à chaque zone, pour chaque patient, un poids de 0 à 1 (score de pertinence, littérature, mesures du patient) |
| `transformer.py` | Garde les 24 zones de plus fort poids, en fait des tokens (vecteur × poids + embedding de zone), CLS + 2 couches |
| `tetes.py` | Deux têtes, sans et avec âge/sexe : un logit (binaire), ou un score de gravité et 3 seuils ordonnés (ordinal, style CORAL) |
| `entrainement.py` | Entraînement par pli à partir des vecteurs d'un CNN |
| `evaluation.py` | Seul code qui lit le test : ensemble des 5 plis, IC 95 % par bootstrap ; en ordinal, BA 4 classes, kappa, matrice de confusion |
| `prediction.py` | Un run prêt à prédire sur n'importe quelle IRM (5 CNN + 5 modèles, moyenne) |

| `--archi` | CNN des zones |
|---|---|
| `origine` | 4 étages de 2 convolutions 3³, BatchNorm, entrée à 2 canaux (IRM dans la zone, probabilité de la zone) |
| `resnet_bn` (PR #1) | `origine` + blocs résiduels, IRM autour de la zone en 3e canal, pooling moyenne + max, zones droites en miroir |

Choix :
- Pas de fuite : CNN, scores des zones, normalisation des mesures et de l'âge sont calculés
  sur le train de chaque pli. Le test n'est lu que par `eval.py`.
- Sélection : au départ, le poids d'une zone ne dépend que de son score (on garde les mieux
  notées) ; le MLP apprend à corriger ce choix selon le patient. Le poids multiplie le
  token, ce qui permet au gradient d'entraîner le sélecteur.
- Deux têtes entraînées ensemble (somme des pertes) et évaluées séparément. Âge + sexe
  seuls donnent le hasard (BA 0,52) : un écart entre les deux têtes vient de l'interaction
  de l'âge avec l'image.
- Choix du modèle sur la validation : meilleure AUC (binaire) ou meilleure BA à 4 classes
  (ordinal) ; arrêt quand la perte de validation ne baisse plus depuis 40 époques.
- Ordinal : les 3 sorties P(> CN), P(> sMCI), P(> pMCI) partagent un score de gravité, les
  seuils sont ordonnés par construction ; perte pondérée par l'inverse des effectifs.

Un autre CNN se branche sans rien changer : il suffit d'écrire
`data/features/<nom>/features_pli{0..4,tous}.npz` avec les clés `features` (float32,
817 × K × 128), `index` (colonne `index` de `sujets.csv`), `zones` (noms des K zones) et
`presente` (bool, 817 × K), puis `python train.py --cnn <nom> --sans-cnn`.

Les expériences non retenues (pré-entraînement par reconstruction masquée, baseline à
4 classes par seuils sur P(AD), CNN ajusté depuis le CNN CN/AD) restent dans l'historique
git (commit `3c89540` et avant).

## Explicabilité (`explicabilite/`)

Plusieurs méthodes, une ou plusieurs par partie du modèle, puis un consensus : une zone
n'est dite importante que si plusieurs méthodes indépendantes le disent, car les méthodes
d'explicabilité se contredisent souvent. On explique la tête sans âge/sexe : le logit de
P(AD) pour `cn_ad`, le score de gravité pour `stades` (positif = vers la maladie), avec la
moyenne des 5 plis.

| Partie | Méthode (`zones_<méthode>.csv`) | Ce qu'elle mesure |
|---|---|---|
| sélecteur | `selection_frequence` | part des sujets où la zone est gardée |
| | `selection_gradxpoids` | effet sur la sortie d'un petit changement du poids d'une zone |
| transformer | `attention_brute` | attention du CLS, dernière couche |
| | `attention_rollout` | flux d'attention à travers les couches |
| | `attention_gradient` | attention pondérée par le gradient de la sortie (Chefer) |
| vecteurs des zones | `occlusion` | changement de sortie quand le vecteur d'une zone est remplacé par sa moyenne du train |
| | `ig_features` | Integrated Gradients sur les vecteurs, sommés par zone |
| | `permutation` | baisse d'AUC quand le vecteur d'une zone est mélangé entre sujets |
| jusqu'au voxel | `voxels_ig` | Integrated Gradients à travers le CNN |
| | `voxels_gradxentree` | gradient × (IRM − référence) |
| | `voxels_ig_aleatoire` | même calcul, modèle réinitialisé : test de cohérence |
| référence | `donnees_d` | d de Cohen des cartes de différence, sans modèle |

La référence des perturbations est la moyenne du train, pas 0 : une IRM à 0 ressemble à du
LCR, donc à de l'atrophie. Une explication ante hoc complète ces méthodes post hoc :
`experiences/grading_zones.py` donne l'AUC de chaque zone seule (tête par zone du CNN).

Consensus (`eval.py --expliquer`, sorties dans `runs/<nom>/explicabilite/`) : les
attentions, l'occlusion, IG, la permutation et les deux méthodes au voxel votent ; le
sélecteur et `donnees_d` servent de référence. Une zone est sûre si au moins 75 % des
méthodes la mettent dans leur top 15, discutée si au moins une, écartée sinon. Fichiers
principaux : `consensus.md` (résumé), `consensus.csv`, `accord_methodes.png` (Spearman
entre méthodes), `consensus_zones.png`, `zones_sures.nii.gz`, `voxels_surs.nii.gz`. Les
`.nii.gz` sont dans l'espace MNI 1 mm recadré (affine de `config.py`), à ouvrir dans
ITK-SNAP ou nilearn.

Pour un sujet (`run.py --expliquer`, sorties `runs/<nom>/explications/<sujet>.pdf` et
`_zones.csv`) : la prédiction, les zones sûres pour ce sujet et leur sens, le rang de chaque
zone dans chaque méthode, les cartes au voxel sur sa propre IRM.

Limites : l'attention et le sélecteur ne voient que les 24 zones gardées ; le sélecteur
donne presque le même choix à tous les patients ; avec 84 sujets (CN/AD) ou 144 (ordinal),
les rangs au-delà des 15 premières zones sont bruités.

## Refaire les expériences

Tous les résultats du rapport sont déjà dans `experiences/bilan.md` et
`runs/*/resultats.md`. Pour tout refaire (environ 15 h de GPU sur une RTX 6000 Ada), après
`python -m preprocess`, lancer les commandes ci-dessous ; chaque `train.py` est suivi de
`python eval.py --nom <même nom>`.

1. Modèles finaux et graines des têtes :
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
2. CNN `resnet_bn` : `python train.py --nom experiences/cn_ad_resnet --tache CN_AD --cnn cn_ad_resnet --archi resnet_bn`,
   pareil pour `stades_resnet`, puis 4 graines de têtes et l'ensemble comme en 1.
3. Variance du CNN : chaque architecture réentraînée en CN/AD avec les graines de CNN 101
   et 102 (`experiences/cn_ad_cnn2`, `cn_ad_cnn3`, `cn_ad_resnet_cnn2`, `cn_ad_resnet_cnn3`),
   puis 4 graines de têtes pour chacune :
   ```bash
   python train.py --nom experiences/cn_ad_cnn2 --tache CN_AD --cnn cn_ad_cnn2 --graine 101
   python train.py --nom experiences/cn_ad_cnn2_graine1 --tache CN_AD --cnn cn_ad_cnn2 --sans-cnn --graine 1
   ```
4. Sélecteur : `experiences/cn_ad_grading` (`--score grading`) et `experiences/cn_ad_libre`
   (`--selecteur libre`), avec `--cnn cn_ad --sans-cnn`, puis 4 graines et l'ensemble ;
   pareil pour `stades`.
5. Explicabilité et grading par zone :
   ```bash
   python eval.py --nom cn_ad --expliquer            # sur le test
   python eval.py --nom cn_ad --expliquer val        # sur la validation -> runs/cn_ad/explicabilite_val/
   python experiences/grading_zones.py cn_ad         # AUC de chaque zone seule (ante hoc)
   ```
6. Test fort : `zones_test_fort.py` donne les zones sûres et trois tirages au hasard de même
   taille parmi les zones utilisées ; on réentraîne sans elles :
   ```bash
   python experiences/zones_test_fort.py cn_ad explicabilite_val   # affiche : sures <zones>, hasard0 <zones>, ...
   python train.py --nom experiences/cn_ad_sans_sures_val --tache CN_AD --cnn cn_ad --sans-cnn --exclure <zones>
   ```
   Pour chaque cas (`sures`, `hasard0..2`), graines 42, 1 et 2 (`..._val_graine1`,
   `..._val_graine2`). Avec les zones trouvées sur le test (`explicabilite`) : une graine,
   runs `experiences/cn_ad_sans_<cas>`. Pareil pour `stades`.
7. Bilan : `python experiences/bilan.py` écrit `experiences/bilan.md` (moyenne ± écart-type
   sur les graines).

La comparaison faite par l'autre partie du groupe avec la première version du code est dans
`data/runs/comparaison.md`.

## Résultats principaux (test, 84 sujets CN/AD, 144 sujets en 4 classes)

Moyenne ± écart-type sur 5 graines des têtes, puis ensemble des 5 graines ; détails et
intervalles de confiance dans le rapport et `experiences/bilan.md`.

| Tâche | Métrique | tête sans âge/sexe | tête avec âge/sexe |
|---|---|---|---|
| CN/AD | accuracy équilibrée | 0,844 ± 0,014 (ensemble 0,850) | 0,844 ± 0,012 (ensemble 0,860) |
| CN/AD | AUC | 0,884 ± 0,007 | 0,899 ± 0,007 |
| 4 classes | accuracy équilibrée (hasard 0,25) | 0,411 ± 0,019 (ensemble 0,420) | 0,430 ± 0,010 (ensemble 0,453) |
| 4 classes | kappa pondéré quadratique | 0,575 ± 0,014 | 0,604 ± 0,008 |
| 4 classes | AUC sMCI/pMCI du score de gravité | 0,682 ± 0,008 | 0,695 ± 0,010 |

Explicabilité : 10 méthodes post hoc et une méthode ante hoc (AUC de chaque zone seule)
s'accordent sur l'hippocampe, l'amygdale et le gyrus parahippocampique ; réentraîner le
modèle sans ces zones coûte plus que sans des zones tirées au hasard.

## Règles communes

- Tout le monde utilise le même découpage : `data/split/split_adni.txt` (par sujet).
- Tout calcul qui utilise les labels (cartes de différence, scores, normalisations) se fait
  sur le train de chaque pli.
- Le modèle se choisit sur la validation ; le test ne sert qu'à l'évaluation finale.
- Aucune IRM ni aucun fichier dérivé des IRM dans le dépôt.

## Différences avec la soutenance

À compléter après la soutenance du 7 décembre.
