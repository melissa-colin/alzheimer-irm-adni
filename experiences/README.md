# Expériences

Tout ce que cite le rapport se refait avec un seul script, depuis la racine du dépôt (sur
deepeirb ; `PY=...` pour choisir l'interpréteur Python) :

```bash
bash experiences/tout.sh cuda:0                     # tout, dans l'ordre
bash experiences/tout.sh cuda:1 "resnet variance"    # seulement certaines parties (deux GPU)
```

Un run déjà évalué (`runs/<nom>/resultats.json`) est sauté. À la fin, `experiences/bilan.md`
résume tout (moyenne ± écart-type sur les graines).

| Partie | Ce qu'elle fait | Runs |
|---|---|---|
| `modeles` | CNN `origine` + têtes (graine 42), puis 4 graines de têtes de plus et l'ensemble | `v1`, `v1_g1..4`, `v1_ens5` ; `o4_zero`, `o4_g1..4`, `o4_ens5` |
| `resnet` | même chose avec le CNN `resnet_bn` (PR #1) | `rn_*`, `o5_*` |
| `selecteur` | sélecteur guidé par le grading du CNN (`--score grading`) et sélecteur sans a priori (`--selecteur libre`) | `v1_grading_*`, `v1_libre_*`, `o4_grading_*`, `o4_libre_*` |
| `explicabilite` | `explain.py --groupe` sur le test et sur la validation, puis `grading_zones.py` | `runs/v1/explicabilite*`, `runs/o4_zero/explicabilite*` |
| `test_fort` | réentraîner sans les zones sûres, contre 3 tirages de zones au hasard ; zones trouvées sur le test (1 graine) et sur la validation (3 graines) | `v1_sans_*`, `v1_val_sans_*`, idem `o4_zero` |
| `variance` | variance du CNN lui-même : `origine` et `resnet_bn` réentraînés en CN/AD avec 2 autres graines, 5 graines de têtes chacun | `cg_*` |

Scripts :
- `grading_zones.py <run>` : AUC de chaque zone seule (tête par zone du CNN) sur la
  validation, comparée au consensus post hoc et aux cartes de différence ;
- `zones_test_fort.py <run> <dossier>` : zones sûres et tirages au hasard pour le test fort ;
- `bilan.py` : le tableau récapitulatif.
