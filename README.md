# Détection d'Alzheimer sur IRM 3D (ADNI)

Projet de vision par ordinateur, I3 option IA, ENSEIRB-MATMECA (2026-2027).
Sujet 2.6 : détecter les stades de la maladie d'Alzheimer à partir d'IRM T1 3D,
puis expliquer quelles régions du cerveau pèsent dans la décision.

## Organisation

| Dossier | Contenu |
|---|---|
| `data/` | Les données ADNI, **non suivies par git** (voir `data/README.md`), et le découpage commun `split_adni.txt` |
| `preprocess/` | Le prétraitement : des IRM fournies aux tableaux utilisés pour l'entraînement |

## Règles communes

- Tout le monde utilise le même découpage : `data/split_adni.txt`.
- Découper par personne d'abord, fabriquer coupes, patchs et augmentations ensuite.
- Tout calcul qui utilise les labels (cartes de différence, sélection de régions) se fait sur le train seul.
- Le test ne sert qu'une fois, pour l'évaluation finale.
- Aucune IRM ni aucun fichier dérivé des IRM dans le dépôt.
