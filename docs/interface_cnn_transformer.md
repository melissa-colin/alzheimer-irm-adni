# Format de sortie de la partie CNN (entrée du transformer)

Pour chaque sujet, le CNN produit **un vecteur de taille D par zone**. Le transformer
reçoit ces K vecteurs comme K tokens.

## Un fichier `.npz` par pli

Dans `data/features/<nom_equipe>/` : `features_pli0.npz` … `features_pli4.npz`, plus
`features_plitous.npz` pour le modèle final.

| Clé | Type, forme | Contenu |
|---|---|---|
| `features` | float32, `[817, K, D]` | le vecteur de chaque zone pour chaque sujet |
| `index` | int, `[817]` | la colonne `index` de `data/preprocessed/sujets.csv`, dans le même ordre |
| `zones` | str, `[K]` | les noms des zones, dans l'ordre de la colonne `nom` de `data/zones/zones.csv` |
| `presente` | bool, `[817, K]` | `False` si la zone est inutilisable pour ce sujet, sinon `True` |

## Règles

- **D = 128**, identique dans tous les fichiers. Pour une autre taille, prévenir avant.
- **K et l'ordre des zones sont les mêmes dans tous les fichiers** : c'est la position
  dans l'axe K qui dit au transformer de quelle zone il s'agit.
- **Pas de fuite** : le CNN du pli k est entraîné uniquement sur les sujets avec
  `split != "test"` et `pli != k` (`data/split/split_adni.txt`). Celui de `plitous` est
  entraîné sur tout sauf le test.
- **Les 817 sujets sont présents dans chaque fichier**, y compris le test et les MCI : on
  applique le CNN du pli, sans l'entraîner dessus.
- Pas de NaN ni d'infini. Pas besoin de normaliser les vecteurs.

## Vérification

```python
import numpy as np
f = np.load("features_pli0.npz")
N, K, D = f["features"].shape
assert N == 817 and D == 128
assert f["index"].shape == (817,) and len(f["zones"]) == K
assert f["presente"].shape == (817, K)
assert np.isfinite(f["features"]).all()
```

## Variante : CNN réentraîné avec le transformer

Fournir une classe PyTorch :
- avec un attribut `out_dim = 128` ;
- dont `forward(zones)` prend une liste de K tenseurs `[B, C, X_k, Y_k, Z_k]`
  (une boîte par zone, dans l'ordre de `zones.csv`) ;
- et renvoie un tenseur `[B, K, 128]`, dans l'ordre du batch.

## Entrées disponibles

- `data/preprocessed/volumes.npy` : 817 × 160 × 200 × 168, uint8 (0 = hors cerveau).
- `data/zones/zones.npz` : pour chaque zone k, `debut_k` (coin de sa boîte dans la grille
  160×200×168) et `zone_k` (probabilité d'appartenance de chaque voxel, 0 à 100).
- `data/mesures/mesures_zones.csv` : intensité, part de LCR et part de cerveau par sujet et par zone.
