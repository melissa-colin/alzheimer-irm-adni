# Modèle

Un fichier par étape du plan. Les étapes 1 et 2 (zones et cartes de différence) sont dans
`preprocess/`.

| Fichier | Étape | Rôle |
|---|---|---|
| `etape3_cnn_zones.py` | 3 | CNN 3D partagé : chaque zone -> un vecteur de 128. Pré-entraîné pli par pli (chaque zone prédit seule la classe). Exporte `data/features/notre_cnn/features_pli<k>.npz` |
| `etape3_pretrain_reconstruction.py` | 3 (variante) | Pré-entraînement auto-supervisé du CNN par reconstruction masquée (50 % de blocs 8³ cachés), sans labels, sur les 653 IRM hors test ; à donner ensuite à `etape3_cnn_zones.py --init` |
| `etape3_selection.py` | 3 | MLP qui donne à chaque zone, pour chaque patient, un poids de 0 à 1 à partir du score de pertinence, de la littérature et des mesures du patient |
| `etape4_transformer.py` | 4 | Garde les k zones de plus fort poids, en fait des tokens (vecteur × poids + embedding de zone), CLS + self-attention |
| `etape5_tetes.py` | 5 | Deux têtes : sans et avec âge/sexe ; le modèle complet sélecteur -> transformer -> têtes |
| `etape6_entrainement.py` | 6 | Entraînement par pli à partir des features d'un CNN ; prédictions enregistrées |
| `etape6_evaluation.py` | 6 | Seul script qui lit le test : ensemble des 5 plis, IC 95 % par bootstrap, zones retenues |
| `etape6_entrainement_ordinal.py` | 6 (4 classes) | Mêmes étapes avec deux têtes ordinales (score de gravité + 3 seuils, CN < sMCI < pMCI < AD), entraînées sur les 4 classes |
| `etape6_evaluation_ordinal.py` | 6 (4 classes) | BA 4 classes, kappa pondéré quadratique, matrice de confusion, AUC CN/AD et sMCI/pMCI tirées du score de gravité |
| `lancer_cnn_ordinal.sh` | 3 à 6 (4 classes) | CNN des zones entraîné sur les 4 classes (`etape3_cnn_zones.py --tache ordinal`, ajusté depuis le CNN CN/AD du même pli ou depuis zéro), puis têtes ordinales et évaluation |
| `quatre_classes_seuils.py` | baseline | 4 classes sans entraînement : 3 seuils sur le P(AD) d'un run CN/AD (CN < sMCI < pMCI < AD) |
| `commun.py` | | Sujets d'un pli, cibles, métriques |

## Lancer

```bash
python model/etape3_cnn_zones.py --tache CN_AD --device cuda:0        # GPU, ~16 s par époque sur une RTX 6000 Ada (≤ 1 h 20 pour 5 plis)
python model/etape6_entrainement.py --nom v1 --cnn notre_cnn --tache CN_AD
python model/etape6_evaluation.py --nom v1
```

Variante avec pré-entraînement : `bash model/lancer_mae.sh v2_mae cuda:0` (features dans
`data/features/cnn_mae/`, run `runs/v2_mae/`). À comparer à `lancer_tout.sh` (run `v1`).

Les résultats vont dans `runs/<nom>/` (non suivi par git) : `config.json`, modèles et
journaux par pli, `predictions_pli<k>.json`, `resultats.json` et `resultats.md`.

## Brancher un autre CNN

`etape6_entrainement.py` ne dépend que du format de `docs/interface_cnn_transformer.md`.
Une équipe qui fournit `data/features/<son_nom>/features_pli<k>.npz` se teste avec
`--cnn <son_nom>`, sans rien changer d'autre.

## Choix

- **Pas de fuite** : CNN, scores des zones, normalisation des mesures et de l'âge sont
  calculés sur le train de chaque pli. Le test n'est lu que par `etape6_evaluation.py`.
- **Sélection** : au départ le poids d'une zone ne dépend que de son score de pertinence
  (on garde les mieux notées) ; le MLP apprend à corriger ce choix selon le patient.
  Le poids multiplie le token, ce qui permet au gradient d'entraîner le sélecteur.
- **Deux têtes** entraînées ensemble (somme des pertes) et évaluées séparément. Sur ce
  dataset, âge + sexe seuls donnent le hasard (BA 0,52) : un écart entre les deux têtes
  vient de l'interaction de l'âge avec l'image.
- **Choix du modèle** : meilleure AUC de validation (moyenne des deux têtes) ; arrêt quand
  la perte de validation ne baisse plus depuis 40 époques.
