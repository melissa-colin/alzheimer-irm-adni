# Prétraitement

Des IRM brutes (`data/raw/adni/`) aux données utilisées par les modèles. Chaque étape
lit les sorties des précédentes et écrit dans `data/` (jamais suivi par git).

```bash
pip install -r requirements.txt
python -m preprocess                   # tout, dans l'ordre (depuis la racine du dépôt)
python -m preprocess cartes scores     # ou seulement certaines étapes
```

| Étape | Utilise les labels ? | Sortie |
|---|---|---|
| 1. Volumes : crâne retiré, recadrage 160×200×168, z-score, 8 bits | non | `data/preprocessed/` |
| 2. Zones : toutes les régions Harvard-Oxford, probabilité 0..1 par voxel | non | `data/zones/` |
| 3. Cartes de différence CN/AD et sMCI/pMCI, corrigées de l'âge | **oui, train du pli seul** | `data/cartes/` |
| 4. Score de pertinence 0..1 de chaque zone + score littérature | **oui, train du pli seul** | `data/scores/` |
| 5. Mesures par sujet et par zone (intensité, LCR, cerveau) | non | `data/mesures/` |

## Choix et pourquoi

- **Atlas** : Harvard-Oxford probabiliste (FSL), le même que
  [HOA06](https://scalablebrainatlas.incf.org/human/HOA06). La version « probabilité
  maximale à 25 % » donnait des zones deux fois trop petites. On garde les voxels de
  probabilité ≥ 5 %, avec leur probabilité comme valeur : les zones ont des bords doux.
- **Gauche / droite** : l'atlas cortical ne les sépare pas ; on coupe par le signe de x.
- **Ventricules** : l'atlas vient d'adultes jeunes ; nos sujets ont 75 ans en moyenne et
  des ventricules plus grands. On ajoute les voxels voisins qui sont du LCR chez au moins
  30 % des 817 sujets (sans labels). Mesuré sur 60 CN et 60 AD, la zone couvre 65 à 68 %
  du LCR ventriculaire voisin, à peu près autant chez CN et AD ; la version « probabilité
  maximale à 25 % » n'en couvrait que 41 à 49 %, et moins chez les AD.
- **Îlots** : on ne garde que la plus grande partie connexe de chaque zone.
- **Âge** : les groupes sont appariés en âge, mais le vieillissement atrophie aussi le
  cerveau. Les cartes de différence retirent l'effet de l'âge estimé sur les CN (ou sMCI).
- **Fuites** : les étapes 3 et 4 utilisent les labels ; elles sont calculées pli par pli,
  sur le train du pli seulement. Le test n'est jamais chargé.
- **Lire les scores avec prudence** : un score mesure une différence *à l'endroit de la
  zone dans l'atlas*, pas forcément l'atrophie de cette structure. Exemple : en CN/AD, le
  noyau caudé sort en tête parce qu'il borde les ventricules, qui s'élargissent chez les AD
  (le recalage n'est qu'affine). Et chaque IRM étant normalisée par sa propre moyenne, les
  régions épargnées (cervelet, putamen) paraissent plus claires chez les malades : d < 0.
- **Scores** : le score d'une zone est le même pour tous les patients. Pour choisir les
  zones selon le patient, utiliser aussi les mesures (`mesures`).

Un fichier par étape (`volumes.py`, `zones.py`, `cartes.py`, `scores.py`, `mesures.py`) ;
`config.py` (à la racine) contient les chemins et les constantes communes (recadrage, seuils, plis).
