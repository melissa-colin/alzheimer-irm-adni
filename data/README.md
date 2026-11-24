# Données

Rien de ce dossier n'est envoyé sur GitHub, sauf ce fichier et `split/`
(règle dans `.gitignore`). Les données ADNI sont soumises à un accord
d'utilisation : on ne les redistribue pas, ni les IRM ni ce qui en est dérivé.

## Organisation

```
data/
├── README.md
├── raw/                         données brutes, jamais modifiées
│   ├── adni.tgz                 archive fournie par l'enseignant (16,7 Go)
│   └── adni/                    archive décompressée
│       ├── README.txt
│       ├── list_standardized_tongtong_2017.csv
│       ├── n_mmni_fADNI_<sujet>_1.5T_t1w.nii.gz       817 IRM T1
│       └── mask_n_mmni_fADNI_<sujet>_1.5T_t1w.nii.gz  817 masques du cerveau
├── split/
│   └── split_adni.txt           découpage commun train / val / test (suivi par git)
├── preprocessed/                étape 1
│   ├── volumes.npy              817 × 160 × 200 × 168, uint8 (0 = hors cerveau)
│   └── sujets.csv               une ligne par sujet, dans l'ordre de volumes.npy
├── zones/                       étape 2
│   ├── zones.csv                catalogue des zones Harvard-Oxford
│   ├── zones.npz                chaque zone dans sa boîte, probabilité 0..100 par voxel
│   ├── zones_atlas.nii.gz       les zones en 4D, grille d'origine (ITK-SNAP)
│   ├── zones_etiquettes.nii.gz  zone la plus probable par voxel (affichage)
│   └── controle_zones.png
├── cartes/                      étape 3 (train seul, par pli)
│   ├── d_<tache>_pli<k>.npy     d de Cohen corrigé de l'âge, voxel par voxel
│   ├── zones_donnees_<tache>_pli<k>.npz   amas où la différence est la plus forte
│   └── cartes_difference.png
├── scores/                      étape 4
│   └── zones_scores.csv         score de pertinence 0..1 de chaque zone, par tâche et par pli
└── mesures/                     étape 5
    └── mesures_zones.csv        par sujet et par zone : intensité, part de LCR, part de cerveau
```

`<tache>` vaut `CN_AD` ou `sMCI_pMCI` ; `<k>` vaut `0` à `4` (validation croisée) ou
`tous` (train + val, pour le modèle final). Le test n'entre jamais dans les étapes 3 et 4.

## Les données brutes

- 817 sujets ADNI-1, IRM 1,5 T, **une seule IRM par sujet**.
- IRM déjà prétraitées par le fournisseur : débruitage, normalisation d'intensité,
  recalage affine dans l'espace MNI, 181 × 217 × 181 voxels de 1 mm (RAS). Le crâne est
  encore présent : l'étape 1 le retire avec le masque.
- `list_standardized_tongtong_2017.csv`, sans en-tête, 11 colonnes : sujet, identifiant
  court, âge, sexe (0 = F, 1 = M), groupe (CN, MCI, AD), conversion (-1 = CN/AD, 3 = pMCI,
  4 = sMCI, 5 = inconnue), MMSE, RAVLT, FAQ, ADAS-11, ADAS-11 encore. Les colonnes 10 et 11
  sont identiques ; CDR-SB et ADAS-13, annoncés dans le README fourni, sont absents.
  Codes « manquant » : -1 et -4.

| Groupe | Sujets |
|---|---|
| CN | 228 |
| AD | 191 |
| sMCI | 129 |
| pMCI | 171 |
| MCI à évolution inconnue | 98 |

Les scores cognitifs (MMSE, ADAS…) ne doivent pas servir d'entrée au modèle : le
diagnostic est en partie défini par eux.

## split_adni.txt

Découpage commun des 817 sujets : train 522, val 131 (pli 0), test 164, stratifié par
groupe, graine 42. Les explications sont en tête du fichier.

```python
import pandas as pd
split = pd.read_csv("data/split/split_adni.txt", sep="\t", comment="#")
```
