# Détection d'Alzheimer sur IRM 3D (ADNI)

Projet de vision par ordinateur, ENSEIRB-MATMECA 2026-2027.
Mélissa Colin, Manal El Abboudi, Aïche Kane, Noé Offredo. Rapport : `docs/rapport/rapport.pdf`.

## Utilisation

Les IRM ADNI ne sont pas fournies (accord d'utilisation). Décompresser l'archive du cours dans `data/raw/adni/`, puis :

```bash
pip install -r requirements.txt
python pretraitement.py                  # IRM -> volumes, zones, scores (environ 1 h)
python train.py                          # modèle à quatre stades CN < sMCI < pMCI < AD, 5 folds, puis le test
python predire.py --sujet 002_S_0295     # prédiction pour un sujet (--expliquer : rapport PDF)
python predire.py --irm irm.nii.gz --masque masque.nii.gz --age 74 --sexe 1 --expliquer
python expliquer.py                      # explicabilité sur tout le test
python expliquer.py graine42 val         # la même chose sur la validation de chaque fold
python expliquer.py graine42 verifier    # délétion, contrôle aléatoire, zones du test fort
```

Un seul modèle, à quatre stades. Il est aussi évalué en CN contre AD et en sMCI contre pMCI : `train.py` écrit
toutes les métriques du rapport dans `runs/graine42/resultats.md`.
`train.py --graine 1` entraîne avec une autre seed (le rapport donne la moyenne des seeds 42, 1, 2, 3 et 4).
Pour essayer d'autres réglages : `train.py --k 8 --dropout 0.1 --lr 1e-4 --epoques 40 --nom essai`, et
`--cnn dossier/` pour partir d'un CNN déjà pré-entraîné. Le modèle va dans `runs/essai/` avec ses réglages
(`reglages.json`), et `predire.py --run essai` ou `expliquer.py essai` l'utilisent.
Les lignes de l'ablation : `--variante sans_transformer` (ou `une_tete`, `softmax`, `libre`, `sans_litterature`,
`grading`, `fixe`, `cnn_gele`, `zero`, `cn_ad`) et `--k`. Le test fort : `--exclure zone1,zone2,...` (zones écrites
par `expliquer.py graine42 verifier`).

## Poids du modèle final

Les poids du modèle du rapport (quatre stades, k = 24, seeds 42, 1, 2, 3 et 4, cinq folds chacune) sont à
télécharger ici, 244 Mo : https://drive.google.com/open?id=1EfQUh77JjcFZW-Seucnfinln5JTgjibI

```bash
tar xzf poids_modele_final.tar.gz                # à la racine du dépôt
python predire.py --sujet 005_S_0814 --expliquer
```

L'archive contient, pour chaque seed, `runs/graine*/` (CNN et modèle de chaque fold, réglages, prédictions
et résultats du test), le CNN pré-entraîné `runs/cnn_pli*.pt` et les scores des zones `data/scores/`.
## Données

Les IRM ADNI ne sont pas fournies : leur accord d'utilisation interdit de les redistribuer, même prétraitées.
Pour refaire les résultats :

1. Demander l'accès aux données sur le site d'ADNI (https://adni.loni.usc.edu, rubrique « Data & Samples »,
   formulaire de demande et acceptation de l'accord d'utilisation).
2. Télécharger les IRM T1 des 817 sujets listés dans `data/split/split_adni.txt` (colonne `sujet`), ou reprendre
   l'archive du cours, qui les contient déjà.
3. Les placer dans `data/raw/adni/` sous les noms de la colonne `fichier`, puis lancer `python pretraitement.py`.

Le même fichier donne le groupe de chaque sujet (CN, sMCI, pMCI, AD) et son découpage (entraînement, validation,
fold, test), utilisé tel quel par tout le code.

## Fichiers

- `pretraitement.py` : crâne retiré, recadrage et z-score des IRM ; 113 zones de l'atlas Harvard-Oxford ;
  score de chaque zone (|d| de Cohen entre classes, corrigé de l'âge, sur l'entraînement de chaque fold).
- `modele.py` : sélecteur des k zones, CNN 3D des zones, transformer, deux têtes ordinales (sans / avec âge et sexe).
- `train.py` : CNN pré-entraîné seul, puis tout le modèle de bout en bout ; évaluation sur le test.
- `predire.py` : prédiction pour une IRM (moyenne des 5 folds).
- `expliquer.py` : dix méthodes d'explicabilité, zones de consensus, rapport PDF d'un patient ; puis délétion sans
  réentraînement, AUC par zone, contrôle aléatoire, zones à retirer au test fort.
- `config.py`, `donnees.py` : chemins, réglages, sujets d'un fold, découpe des zones.

Le découpage entraînement / validation / test est dans `data/split/split_adni.txt`.
