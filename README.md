# Détection d'Alzheimer sur IRM 3D (ADNI)

Projet de vision par ordinateur, I3 option IA, ENSEIRB-MATMECA (2026-2027), sujet 2.6.
Mélissa Colin, Manal El Abboudi, Aïche Kane, Noé Offredo.

Détecter les stades de la maladie d'Alzheimer (CN, sMCI, pMCI, AD) à partir d'IRM T1 3D,
puis expliquer quelles régions du cerveau pèsent dans la décision. Le cerveau est découpé
en 113 zones anatomiques (atlas Harvard-Oxford) ; un CNN 3D partagé encode chaque zone,
un sélecteur garde les 24 zones les plus utiles pour chaque patient, un transformer les
combine, et deux têtes (sans / avec âge et sexe) donnent la prédiction, binaire (CN/AD) ou
ordinale (CN < sMCI < pMCI < AD).

## Contenu du rendu

| Chemin | Contenu |
|---|---|
| `docs/rapport/rapport.pdf` | Le rapport (8 pages + annexes) ; source `rapport.tex`, bibliographie `refs.bib` |
| `docs/soutenance/soutenance.pdf` | Les slides de la soutenance ; source `soutenance.tex` |
| `train.py`, `eval.py`, `run.py` | Les commandes : entraîner ; évaluer et expliquer sur le test ; prédire et expliquer pour une IRM |
| `preprocess/` | Le prétraitement, un fichier par étape (`python -m preprocess`) |
| `model/` | Le modèle : CNN des zones, sélecteur, transformer, têtes, entraînement, évaluation, prédiction |
| `explicabilite/` | Les méthodes d'explicabilité, le rapport PDF d'un sujet, l'analyse de groupe et le consensus |
| `experiences/` | Les expériences complémentaires (graines, test fort, grading) et leur bilan `bilan.md` |
| `config.py`, `donnees.py` | Chemins et constantes ; sujets d'un pli, préparation d'une IRM, mesures et découpe des zones |
| `runs/*/resultats.md`, `data/runs/` | Résultats chiffrés des runs (sans les poids) |
| `data/split/split_adni.txt` | Le découpage commun train / val / test, par sujet |
| `docs/` | Rapport, slides, et le format d'échange entre le CNN des zones et le transformer |

Chaque dossier a son `README.md`.

## Données et poids (non inclus)

- **IRM ADNI** : soumises à l'accord d'utilisation ADNI, elles ne sont pas redistribuées.
  Placer l'archive fournie dans `data/raw/` et la décompresser dans `data/raw/adni/` (voir
  `data/README.md`), puis `python -m preprocess` (environ 1 h, 4,4 Go de volumes).
- **Poids des modèles** : non inclus (taille et données dérivées d'ADNI). Ils se refont avec
  `train.py` (environ 1 h 30 pour le CNN des zones et 10 min pour le reste, sur une RTX 6000
  Ada), et les membres du groupe qui ont accès à ADNI peuvent les récupérer auprès de nous.
  Avec les poids, `run.py` prédit en quelques secondes sur CPU.

## Utilisation

```bash
pip install -r requirements.txt
python -m preprocess                                     # IRM brutes -> data/ (volumes, zones, cartes, scores, mesures)
python train.py --nom cn_ad --tache CN_AD                 # modèle CN/AD -> runs/cn_ad/
python train.py --nom stades --tache ordinal              # modèle 4 stades -> runs/stades/
python eval.py --nom cn_ad                                # résultats sur le test -> runs/cn_ad/resultats.md
python run.py --nom cn_ad --sujet 002_S_0295              # prédiction pour un sujet (ou --irm/--masque)
python run.py --nom cn_ad --sujet 002_S_0295 --expliquer  # + PDF d'explication pour ce sujet
python eval.py --nom cn_ad --expliquer                    # + explicabilité sur tout le test et consensus
```

Chaque commande a son aide (`python train.py -h`). Modèles finaux, à la racine de `runs/` :
`cn_ad` (CN contre AD) et `stades` (4 stades ordonnés CN < sMCI < pMCI < AD), avec le CNN
`origine`, et `cn_ad_ensemble` / `stades_ensemble` (ensemble de 5 graines). Les runs des
expériences sont dans `runs/experiences/` (voir `experiences/README.md`).

Options utiles :

| Commande | Option | Effet |
|---|---|---|
| `train.py` | `--archi origine\|resnet_bn` | CNN des zones (défaut `origine`) |
| `train.py` | `--sans-cnn` | garder le CNN déjà entraîné (`--cnn`), ne réentraîner que le reste |
| `train.py` | `--graine` | graine du CNN et des têtes |
| `train.py` | `--score donnees\|grading` | score de pertinence des zones : cartes de différence, ou AUC de chaque zone seule d'après le CNN (train du pli) |
| `train.py` | `--selecteur apriori\|libre` | sélecteur initialisé par le score, ou MLP seul sans a priori |
| `train.py` | `--exclure z1,z2,...` | zones interdites au modèle (test fort : réentraîner sans elles) |
| `eval.py` | `--nom r1 r2 ... --sortie ens` | ensemble de plusieurs runs (graines), résultats dans `runs/ens/` |
| `eval.py` | `--expliquer [val]` | explicabilité de groupe sur le test, ou sur la validation (chaque modèle explique son pli) |
| `run.py` | `--expliquer` | PDF d'explication pour l'IRM (environ 40 s sur GPU) |

Les options du run (`--score`, `--selecteur`, `--exclure`, CNN) sont gardées dans
`runs/<nom>/config.json` : `run.py` et `eval.py` les reprennent seules.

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

## Choix du CNN des zones

Le CNN des zones se choisit avec `--archi` (contribution de la PR #1) :

| `--archi` | CNN |
|---|---|
| `origine` | 4 étages de 2 convolutions 3³, BatchNorm, entrée à 2 canaux (IRM dans la zone, probabilité de la zone) |
| `resnet_bn` | `origine` + blocs résiduels, IRM autour de la zone en 3e canal, pooling moyenne + max, zones droites en miroir |

Les résultats de tout ce que cite le rapport (modèles, graines, CNN, explicabilité, test fort)
sont dans `experiences/bilan.md` ; les commandes pour tout refaire sont dans
`experiences/README.md`. La comparaison faite par
l'autre partie du groupe avec la première version du code reste dans `data/runs/comparaison.md`.

## Règles communes

- Tout le monde utilise le même découpage : `data/split/split_adni.txt` (par sujet).
- Tout calcul qui utilise les labels (cartes de différence, scores, normalisations) se fait
  sur le train de chaque pli.
- Le modèle se choisit sur la validation ; le test ne sert qu'à l'évaluation finale.
- Aucune IRM ni aucun fichier dérivé des IRM dans le dépôt.

## Différences avec la soutenance

À compléter après la soutenance du 7 décembre.
