# Données

Rien de ce dossier n'est envoyé sur GitHub, sauf ce fichier et `split_adni.txt`
(règle dans `.gitignore`). Les données ADNI sont soumises à un accord
d'utilisation : on ne les redistribue pas.

## Où mettre les données

Copier ici le dossier fourni par l'enseignant :

```
data/
├── README.md
├── split_adni.txt
└── adni/
    ├── README.txt
    ├── list_standardized_tongtong_2017.csv
    ├── n_mmni_fADNI_<sujet>_1.5T_t1w.nii.gz        (817 IRM T1)
    └── mask_n_mmni_fADNI_<sujet>_1.5T_t1w.nii.gz   (817 masques du cerveau)
```

## Contenu

- 817 sujets ADNI-1, IRM 1,5 T, **une seule IRM par sujet**.
- IRM déjà prétraitées : débruitage, normalisation d'intensité, recalage affine
  dans l'espace MNI, 181 × 217 × 181 voxels de 1 mm (orientation RAS). Le crâne
  est encore présent : on le retire avec le masque.
- `list_standardized_tongtong_2017.csv`, sans en-tête, 11 colonnes : sujet,
  identifiant court, âge, sexe (0 = F, 1 = M), groupe (CN, MCI, AD), conversion
  (-1 = CN/AD, 3 = pMCI, 4 = sMCI, 5 = inconnue), MMSE, RAVLT, FAQ, ADAS-11,
  ADAS-11 encore (les colonnes 10 et 11 sont identiques ; CDR-SB et ADAS-13
  annoncés dans le README fourni sont absents). Codes « manquant » : -1, -4.

| Groupe | Sujets |
|---|---|
| CN | 228 |
| AD | 191 |
| sMCI | 129 |
| pMCI | 171 |
| MCI à évolution inconnue | 98 |

Les scores cognitifs (MMSE, ADAS…) ne doivent pas servir d'entrée au modèle :
le diagnostic est en partie défini par eux.

## split_adni.txt

Découpage commun train / val / test des 817 sujets (64 / 16 / 20 %), stratifié
par groupe, graine 42. Les explications sont en tête du fichier.

```python
import pandas as pd
split = pd.read_csv("data/split_adni.txt", sep="\t", comment="#")
```
