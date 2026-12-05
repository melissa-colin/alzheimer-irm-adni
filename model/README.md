# Modèle

Un fichier par partie du modèle. Deux tâches avec le même code :
- `CN_AD` (binaire) ;
- `ordinal` (4 classes ordonnées CN < sMCI < pMCI < AD).

| Fichier | Rôle |
|---|---|
| `cnn.py` | CNN 3D partagé : chaque zone -> un vecteur de 128, entraîné pli par pli (chaque zone prédit seule la classe). 3 architectures au choix (`--archi`). Écrit `data/features/<cnn>/encodeur_pli<k>.pt` et `features_pli<k>.npz` |
| `selection.py` | MLP qui donne à chaque zone, pour chaque patient, un poids de 0 à 1 (score de pertinence, littérature, mesures du patient) |
| `transformer.py` | Garde les k zones de plus fort poids, en fait des tokens (vecteur × poids + embedding de zone), CLS + couches `nn.TransformerEncoderLayer` |
| `tetes.py` | Deux têtes, sans et avec âge/sexe : un logit (binaire), ou un score de gravité et 3 seuils ordonnés (ordinal, style CORAL) ; le modèle complet |
| `entrainement.py` | Entraînement par pli à partir des vecteurs d'un CNN ; prédictions enregistrées |
| `evaluation.py` | Seul code qui lit le test : ensemble des 5 plis, IC 95 % par bootstrap (scipy) ; en ordinal, BA 4 classes, kappa, matrice de confusion, AUC CN/AD et sMCI/pMCI |
| `prediction.py` | Un run prêt à prédire sur n'importe quelle IRM (5 CNN + 5 modèles, moyenne) |

## Lancer

```bash
python train.py --nom v1 --tache CN_AD --cnn notre_cnn          # modèle CN/AD
python train.py --nom o4_zero --tache ordinal --cnn cnn_ord     # modèle 4 classes
python train.py --nom essai --tache ordinal --cnn cnn_ord --sans-cnn   # garder le CNN, réentraîner le reste
python eval.py --nom v1
python eval.py --nom v1 v1_g1 v1_g2 v1_g3 v1_g4 --sortie v1_ens5   # ensemble de 5 graines
python run.py --nom o4_zero --sujet 002_S_0295
```

Options de `train.py` qui changent le modèle (gardées dans `runs/<nom>/config.json`) :
- `--archi origine|resnet_bn|resnet_gn` : CNN des zones (`cnn.py`) ; défaut `resnet_bn`, les
  modèles retenus utilisent `origine` ;
- `--score grading` : le score de pertinence donné au sélecteur est l'AUC de chaque zone
  seule d'après la tête par zone du CNN, sur le train du pli (`entrainement.score_grading`),
  au lieu du score des cartes de différence ;
- `--selecteur libre` : sélecteur sans terme a priori (`selection.py`) ;
- `--exclure z1,z2,...` : ces zones ont un poids nul, le modèle ne peut pas les garder
  (`tetes.ModeleComplet`, masque).

Le CNN prend environ 16 s par époque en CN/AD et 28 s en ordinal sur une RTX 6000 Ada
(au plus 60 époques × 5 plis). Les résultats vont dans `runs/<nom>/` (non suivi par git) :
`config.json`, modèles et journaux par pli, `predictions_pli<k>.json`, `resultats.json`
et `resultats.md`.

## Brancher un autre CNN

L'entraînement du modèle ne dépend que du format de `docs/interface_cnn_transformer.md`.
Une équipe qui fournit `data/features/<son_nom>/features_pli<k>.npz` se teste avec
`python train.py --cnn <son_nom> --sans-cnn`, sans rien changer d'autre.

## Choix

- **Pas de fuite** : CNN, scores des zones, normalisation des mesures et de l'âge sont
  calculés sur le train de chaque pli. Le test n'est lu que par `eval.py`.
- **Sélection** : au départ, le poids d'une zone ne dépend que de son score de pertinence
  (on garde les mieux notées) ; le MLP apprend à corriger ce choix selon le patient.
  Le poids multiplie le token, ce qui permet au gradient d'entraîner le sélecteur.
- **Deux têtes** entraînées ensemble (somme des pertes) et évaluées séparément. Sur ce
  dataset, âge + sexe seuls donnent le hasard (BA 0,52) : un écart entre les deux têtes
  vient de l'interaction de l'âge avec l'image.
- **Choix du modèle** : meilleure AUC de validation (binaire) ou meilleure BA à 4 classes
  (ordinal), moyenne des deux têtes ; arrêt quand la perte de validation ne baisse plus
  depuis 40 époques.
- **Ordinal** : les 3 sorties P(classe > CN), P(> sMCI), P(> pMCI) partagent un score de
  gravité, les seuils sont ordonnés par construction ; perte pondérée par l'inverse de
  l'effectif de chaque classe.

Les expériences non retenues ont été retirées du code et restent dans l'historique git
(commit `3c89540` et avant) :
- pré-entraînement par reconstruction masquée : aucun gain ;
- baseline à 4 classes par seuils sur P(AD) : remplacée par la tête ordinale ;
- CNN ajusté depuis le CNN CN/AD : non retenu sur la validation.
