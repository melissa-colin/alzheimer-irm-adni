#!/bin/bash
# Entraîne et évalue chaque CNN sur chaque tâche, puis affiche la comparaison.
#   bash comparer_tout.sh                                  # 3 CNN × 3 tâches
#   ARCHIS="origine resnet_bn" bash comparer_tout.sh CN_AD # une partie seulement
# Un run déjà évalué est sauté : on peut relancer après une coupure.
set -e
cd "$(dirname "$0")"
TACHES=${@:-"CN_AD sMCI_pMCI ordinal"}
ARCHIS=${ARCHIS:-"origine resnet_bn resnet_gn"}
PY=${PY:-"uv run python"}

for tache in $TACHES; do
  for archi in $ARCHIS; do
    nom="${archi}_${tache}"
    if [ -f "runs/$nom/resultats.json" ]; then
      echo "== $nom déjà fait"
      continue
    fi
    echo "== $(date '+%H:%M') $nom"
    $PY train.py --nom "$nom" --tache "$tache" --cnn "cnn_$nom" --archi "$archi" 2>&1 | tee "log_$nom.txt"
    $PY eval.py --nom "$nom"
  done
done

$PY comparer.py $TACHES
