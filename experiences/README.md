# Expériences complémentaires

Les expériences faites après les modèles principaux (`v1` en CN/AD, `o4_zero` en 4 classes),
pour mesurer la variance, tester des variantes et vérifier l'explicabilité. Toutes se
lancent depuis la racine du dépôt avec `experiences/lancer.sh` :

```bash
bash experiences/lancer.sh <expérience> cuda:0      # PY=... pour choisir l'interpréteur Python
python experiences/bilan.py                         # tableau récapitulatif -> experiences/bilan.md
```

Un run déjà évalué (`runs/<nom>/resultats.json`) est sauté : on peut relancer après une coupure.

| Expérience | Ce qu'elle fait | Runs |
|---|---|---|
| `graines` | réentraîne les têtes de `v1` et `o4_zero` avec 4 autres graines (CNN gardé), puis l'ensemble des 5 | `v1_g1..4`, `o4_g1..4`, `v1_ens5`, `o4_ens5` |
| `test_fort` | réentraîne sans les zones « sûres » du consensus (calculé sur le test), contre 3 tirages de zones au hasard de même taille | `v1_sans_sures`, `v1_sans_hasard0..2`, idem `o4_zero_*` |
| `test_fort_val` | même test, avec les zones sûres trouvées sur la validation (`explain.py --groupe --partie val`), 3 graines par condition | `v1_val_sans_<cas>_g<graine>`, idem `o4_zero_*` |
| `grading` | sélecteur guidé par le grading du CNN (`--score grading`), 5 graines | `v1_grading_g*`, `o4_grading_g*`, `*_grading_ens5` |
| `libre` | sélecteur sans terme a priori (`--selecteur libre`), 5 graines | `v1_libre_g*`, `o4_libre_g*`, `*_libre_ens5` |
| `cnn_graines` | variance du CNN lui-même : `origine` et `resnet_bn` réentraînés en CN/AD avec les graines 1 et 2, chacun avec 5 graines de têtes | `cg_<archi>_s<s>_g<g>` |
| `resnet_pr` | CNN `resnet_bn` de la PR #1 (poids reçus) avec exactement les mêmes têtes que `v1` | `rn_g*`, `rn_ens5` |
| `resnet` | CNN `resnet_bn` entraîné en ordinal | `o5_resnet` |

Scripts :
- `zones_test_fort.py <run> [n] [dossier]` : zones sûres et tirages au hasard (parmi les
  zones gardées pour au moins la moitié des sujets) ; `dossier` = `explicabilite` (test)
  ou `explicabilite_val` (validation) ;
- `grading_zones.py <run>` : explication ante hoc, AUC de chaque zone seule (tête par zone
  du CNN) en validation, comparée au consensus des méthodes post hoc ;
- `exporter_features.py <cnn>` : vecteurs des zones à partir d'encodeurs reçus, pour
  `train.py --sans-cnn` ;
- `bilan.py` : tableau récapitulatif.

Résultats : `experiences/bilan.md` (moyenne ± écart-type sur les graines, ensembles, test
fort) et `runs/<nom>/resultats.md` pour chaque run (validation et test avec IC à 95 %).
Les modèles se choisissent sur la validation ; les modèles principaux ont été fixés avant
ces expériences, et nous n'en changeons pas après avoir vu le test.
