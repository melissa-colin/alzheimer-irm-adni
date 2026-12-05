# Détection d'Alzheimer sur IRM 3D (ADNI)

Projet de vision par ordinateur, I3 option IA, ENSEIRB-MATMECA (2026-2027).
Sujet 2.6 : détecter les stades de la maladie d'Alzheimer à partir d'IRM T1 3D,
puis expliquer quelles régions du cerveau pèsent dans la décision.

## Utilisation

```bash
pip install -r requirements.txt
python -m preprocess                                   # IRM brutes -> data/ (volumes, zones, cartes, scores, mesures)
python train.py --nom v1 --tache CN_AD --cnn notre_cnn  # CNN des zones + modèle, 5 plis -> runs/v1/
python eval.py --nom v1                                # résultats sur le test -> runs/v1/resultats.md
python run.py --nom v1 --sujet 002_S_0295              # prédiction pour un sujet (ou --irm/--masque)
python explain.py --nom v1 --sujet 002_S_0295          # PDF d'explication pour ce sujet
python explain.py --nom v1 --groupe                    # explicabilité sur tout le test + consensus
```

Chaque commande a son aide : `python train.py -h`. Deux tâches : `CN_AD` (binaire) et
`ordinal` (CN < sMCI < pMCI < AD). Modèles retenus : `v1` (CN/AD, CNN `notre_cnn`) et
`o4_zero` (4 classes, CNN `cnn_ord`).

## Choix du CNN des zones

Copie de `alzheimer-irm-adni` où l'on peut choisir le CNN des zones avec `--archi` :

| `--archi` | CNN |
|---|---|
| `origine` | le CNN de `alzheimer-irm-adni` |
| `resnet_bn` (défaut) | `origine` + blocs résiduels, IRM autour de la zone en 3e canal, pooling moyenne + max, zones droites en miroir |
| `resnet_gn` | notre première version : GroupNorm, IRM autour de la zone à la place de l'IRM masquée |

```bash
bash comparer_tout.sh             # les 3 CNN sur les 3 tâches, puis comparaison.md
python comparer.py                # refaire le tableau à partir des runs existants
```

## Organisation

| Dossier | Contenu |
|---|---|
| `data/` | Les données ADNI, **non suivies par git** (voir `data/README.md`), et le découpage commun `split_adni.txt` |
| `preprocess/` | Le prétraitement, un fichier par étape (voir son `README.md`) |
| `model/` | Le modèle : `cnn.py`, `selection.py`, `transformer.py`, `tetes.py`, `entrainement.py`, `evaluation.py`, `prediction.py` |
| `explicabilite/` | Les méthodes d'explicabilité, le rapport d'un sujet, l'analyse de groupe et le consensus |
| `config.py`, `donnees.py` | Chemins et constantes ; sujets d'un pli, préparation d'une IRM, mesures et découpe des zones |
| `runs/` | Modèles entraînés et résultats (non suivi par git) |
| `docs/` | Le format d'échange entre le CNN et le transformer |

## Règles communes

- Tout le monde utilise le même découpage : `data/split/split_adni.txt`.
- Découper par personne d'abord, fabriquer coupes, patchs et augmentations ensuite.
- Tout calcul qui utilise les labels (cartes de différence, sélection de régions) se fait sur le train seul.
- Le test ne sert qu'une fois, pour l'évaluation finale.
- Aucune IRM ni aucun fichier dérivé des IRM dans le dépôt.
