#!/usr/bin/env bash
# Enchaîne tout le modèle sur les 5 plis : CNN des zones -> sélecteur + transformer + deux
# têtes -> évaluation sur le test. À lancer depuis la racine du dépôt, par exemple :
#   tmux new -s modele 'bash model/lancer_tout.sh v1 cuda:1 2>&1 | tee runs/v1.log'
set -euo pipefail
NOM=${1:-v1}
DEVICE=${2:-cuda:0}
PY=${PY:-python}
mkdir -p runs
cd model
$PY etape3_cnn_zones.py --tache CN_AD --plis 0,1,2,3,4 --device "$DEVICE"
$PY etape6_entrainement.py --nom "$NOM" --cnn notre_cnn --tache CN_AD --device "$DEVICE"
$PY etape6_evaluation.py --nom "$NOM"
