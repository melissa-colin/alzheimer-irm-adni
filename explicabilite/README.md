# Explicabilité

Plusieurs méthodes d'explicabilité, une ou plusieurs par partie du modèle, puis un
consensus : une zone n'est dite importante que si plusieurs méthodes indépendantes
le disent. Les méthodes d'explicabilité se contredisent souvent (Krishna et al.,
`krishna2025disagreement`) : une seule carte ne prouve rien.

```bash
# toutes les méthodes puis le consensus, pour un run de model/ (binaire ou ordinal)
bash explicabilite/lancer_explicabilite.sh v1 cuda:0
bash explicabilite/lancer_explicabilite.sh o4_zero cuda:0
python explicabilite/06_figures_methodes.py --nom v1     # une carte par méthode
```

Sorties : `runs/<nom>/explicabilite/` (hors git : elles viennent des IRM ADNI).

## Ce qui est expliqué

La tête **sans** âge/sexe (l'image seule) : le logit de P(AD) pour un run CN/AD (`v1`),
le score de gravité pour un run ordinal (`o4_zero`). Positif = pousse vers la maladie.
Sujets du test étiquetés, modèles des 5 plis, moyenne sur les plis.

## Méthodes, par partie du modèle

| Script | Partie | Méthode (fichier `zones_<méthode>.csv`) | Ce qu'elle mesure | Référence |
|---|---|---|---|---|
| `01_selecteur.py` | sélecteur (étape 3) | `selection_poids`, `selection_frequence` | où le modèle regarde (poids moyen, part des sujets où la zone est gardée) | |
| | | `selection_gradxpoids` | effet sur la sortie d'un petit changement du poids d'une zone | `shrikumar2017not` |
| `02_transformer.py` | transformer (étape 4) | `attention_brute` | attention du CLS, dernière couche | `jain2019attention` (limites) |
| | | `attention_rollout` | flux d'attention à travers les couches | `abnar2020quantifying` |
| | | `attention_gradient` | attention pondérée par le gradient de la sortie | `chefer2021transformer` |
| `03_zones_features.py` | vecteurs des zones (sortie du CNN) | `occlusion` | changement de sortie quand le vecteur d'une zone est remplacé par sa moyenne du train | `zeiler2013visualizing` |
| | | `ig_features` | Integrated Gradients sur les vecteurs, sommés par zone | `sundararajan2017axiomatic` |
| | | `permutation` | baisse d'AUC quand le vecteur d'une zone est mélangé entre sujets | `fisher2019all` |
| `04_voxels.py` | tout le modèle, jusqu'au voxel | `voxels_ig` (+ cartes `.nii.gz`) | Integrated Gradients à travers le CNN | `sundararajan2017axiomatic` |
| | | `voxels_gradxentree` (+ cartes) | gradient × (IRM − référence), au point IRM | `shrikumar2017not` |
| | | `--aleatoire` | même calcul, modèle réinitialisé : test de cohérence | `adebayo2020sanity` |
| `05_consensus.py` | | `donnees_d` | référence sans modèle : d de Cohen des cartes de différence | |

**Référence des perturbations : la moyenne du train, pas 0.** Une IRM à 0 ressemble à
du LCR, donc à de l'atrophie, et biaise l'explication (piège vu dans le POC).

## Consensus (`05_consensus.py`)

- **Méthodes de décision** (elles votent) : les 3 attentions, occlusion, IG sur les
  vecteurs, permutation, IG et gradient × entrée au voxel.
- **Références** (elles ne votent pas) : le sélecteur (où le modèle regarde) et les
  données seules (`donnees_d`).
- Statut d'une zone selon la part des méthodes qui la mettent dans leur top 15 :
  - **sûre** : au moins 75 % (`--top`, `--seuil`) ;
  - **discutée** : au moins une méthode, mais moins de 75 % ;
  - **écartée** : aucune.

| Fichier | Contenu |
|---|---|
| `consensus.md` | résumé : zones sûres, zones discutées et quelles méthodes les citent, accord entre méthodes, voxels |
| `consensus.csv` | toutes les zones : part des méthodes, rang moyen, rang dans chaque méthode, statut |
| `accord_methodes.csv`, `.png` | corrélation de Spearman entre les classements des 113 zones |
| `consensus_zones.png` | top 30 des zones × méthodes |
| `consensus_coupes.png` | coupes des masques sur une IRM moyenne |
| `consensus.nii.gz` | part des méthodes, peinte sur chaque zone |
| `zones_sures.nii.gz`, `zones_discutees.nii.gz` | masques binaires des zones |
| `voxels_accord.nii.gz` | nombre de sources (IG, grad × entrée, \|d\| des données) mettant le voxel dans leur top 5 % |
| `voxels_surs.nii.gz` | voxels où les trois sources s'accordent |
| `voxels_modele_seul.nii.gz` | voxels utilisés par le modèle là où la différence de groupe est faible : à vérifier |
| `planche_zones.png`, `planche_voxels.png` | toutes les méthodes, une ligne chacune, sur les mêmes coupes (hippocampe gauche) : `06_figures_methodes.py` |
| `methodes/*.png` | la carte de chaque méthode seule |
| `voxels_<méthode>_<classe>.nii.gz`, `_abs` | cartes au voxel signées par classe, et en valeur absolue |

Les `.nii.gz` sont dans l'espace MNI 1 mm (grille recadrée, affine de
`preprocess/config.py`) : on les ouvre dans ITK-SNAP par-dessus une IRM, ou avec nilearn.

## Limites

- L'attention et le sélecteur ne voient que les 24 zones gardées : toutes les autres
  ont 0, et les méthodes sur les vecteurs aussi (le top-k coupe le gradient).
- Le sélecteur donne presque le même choix à tous les patients (paramètre `a` proche
  de 1) : `selection_*` reflète surtout le score des cartes de différence.
- Explications sur 84 sujets (CN/AD) ou 144 (ordinal) : les rangs au-delà des 15
  premières zones sont bruités.
- Le test fort (réentraîner sans une zone et mesurer la perte) n'est pas fait ici.
