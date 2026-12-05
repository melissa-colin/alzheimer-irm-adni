# Explicabilité

Plusieurs méthodes d'explicabilité, une ou plusieurs par partie du modèle, puis un
consensus : une zone n'est dite importante que si plusieurs méthodes indépendantes
le disent. Les méthodes d'explicabilité se contredisent souvent (Krishna et al.,
`krishna2025disagreement`) : une seule carte ne prouve rien.

```bash
python run.py --nom stades --sujet 002_S_0295 --expliquer     # PDF pour un sujet
python run.py --nom cn_ad --irm t1.nii.gz --masque masque.nii.gz --age 74 --sexe 1 --expliquer
python eval.py --nom cn_ad --expliquer                            # tout le test + consensus
python eval.py --nom cn_ad --expliquer val                        # idem sur la validation (runs/<nom>/explicabilite_val/)
```

Avec `--partie val`, chaque modèle de pli explique les sujets de validation de son pli :
les zones sûres ne dépendent alors pas du test (utilisé pour le test fort,
`experiences/README.md`). Une explication ante hoc complète ces méthodes post hoc :
`experiences/grading_zones.py` donne l'AUC de chaque zone seule (tête par zone du CNN).

**Pour un sujet** (`runs/<nom>/explications/<sujet>.pdf` et `<sujet>_zones.csv`) :
1. la prédiction ;
2. les zones sûres pour ce sujet et leur sens (vers la maladie ou vers le sain) ;
3. le rang de chaque zone dans chaque méthode ;
4. les cartes au voxel et les zones sûres sur sa propre IRM.

Fichiers : `methodes.py` (les méthodes), `sujet.py` (rapport PDF d'un sujet), `groupe.py`
(tout le test et consensus), `figures.py` (cartes nilearn).

Sorties du mode `--groupe` : `runs/<nom>/explicabilite/` (hors git : elles viennent des IRM ADNI).
Bibliothèques : captum (Integrated Gradients, occlusion, gradient × entrée), nilearn (figures).
Seules les lectures de l'attention sont écrites à la main (pas de bibliothèque pour un
transformer maison).

## Ce qui est expliqué

La tête **sans** âge/sexe (l'image seule) : le logit de P(AD) pour le modèle CN/AD (`cn_ad`),
le score de gravité pour le modèle 4 stades (`stades`). Positif = pousse vers la maladie.
Sujets du test étiquetés, modèles des 5 plis, moyenne sur les plis.

## Méthodes, par partie du modèle

| Partie | Méthode (fichier `zones_<méthode>.csv`) | Ce qu'elle mesure | Référence |
|---|---|---|---|
| sélecteur (étape 3) | `selection_frequence` | où le modèle regarde (part des sujets où la zone est gardée) | |
| | `selection_gradxpoids` | effet sur la sortie d'un petit changement du poids d'une zone | `shrikumar2017not` |
| transformer (étape 4) | `attention_brute` | attention du CLS, dernière couche | `jain2019attention` (limites) |
| | `attention_rollout` | flux d'attention à travers les couches | `abnar2020quantifying` |
| | `attention_gradient` | attention pondérée par le gradient de la sortie | `chefer2021transformer` |
| vecteurs des zones (sortie du CNN) | `occlusion` | changement de sortie quand le vecteur d'une zone est remplacé par sa moyenne du train | `zeiler2013visualizing` |
| | `ig_features` | Integrated Gradients sur les vecteurs, sommés par zone | `sundararajan2017axiomatic` |
| | `permutation` | baisse d'AUC quand le vecteur d'une zone est mélangé entre sujets | `fisher2019all` |
| tout le modèle, jusqu'au voxel | `voxels_ig` (+ cartes `.nii.gz`) | Integrated Gradients à travers le CNN | `sundararajan2017axiomatic` |
| | `voxels_gradxentree` (+ cartes) | gradient × (IRM − référence), au point IRM | `shrikumar2017not` |
| | `--aleatoire` | même calcul, modèle réinitialisé : test de cohérence | `adebayo2020sanity` |
| | `donnees_d` | référence sans modèle : d de Cohen des cartes de différence | |

**Référence des perturbations : la moyenne du train, pas 0.** Une IRM à 0 ressemble à
du LCR, donc à de l'atrophie, et biaise l'explication (piège vu dans le POC).

## Consensus (`--groupe`)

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
| `planche_zones.png`, `planche_voxels.png` | toutes les méthodes, une ligne chacune, sur les mêmes coupes (hippocampe gauche) : `--groupe` |
| `methodes/*.png` | la carte de chaque méthode seule |
| `voxels_<méthode>_<classe>.nii.gz`, `_abs` | cartes au voxel signées par classe, et en valeur absolue |

Les `.nii.gz` sont dans l'espace MNI 1 mm (grille recadrée, affine de
`config.py`) : on les ouvre dans ITK-SNAP par-dessus une IRM, ou avec nilearn.

## Limites

- L'attention et le sélecteur ne voient que les 24 zones gardées : toutes les autres
  ont 0, et les méthodes sur les vecteurs aussi (le top-k coupe le gradient).
- Le sélecteur donne presque le même choix à tous les patients (paramètre `a` proche
  de 1) : `selection_*` reflète surtout le score des cartes de différence.
- Explications sur 84 sujets (CN/AD) ou 144 (ordinal) : les rangs au-delà des 15
  premières zones sont bruités.
- Le test fort (réentraîner sans une zone et mesurer la perte) n'est pas fait ici.
