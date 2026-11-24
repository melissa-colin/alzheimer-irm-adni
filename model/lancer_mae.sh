#!/usr/bin/env bash
# Variante avec pré-entraînement auto-supervisé par reconstruction masquée :
# pré-entraînement (sans labels, hors test) -> ajustement du CNN pli par pli -> sélecteur +
# transformer + deux têtes -> évaluation. Même plis, même test que lancer_tout.sh.
#   tmux new -s mae 'bash model/lancer_mae.sh v2_mae cuda:0 2>&1 | tee runs/v2_mae.log'
set -euo pipefail
NOM=${1:-v2_mae}
DEVICE=${2:-cuda:0}
SORTIE=${3:-cnn_mae}
PY=${PY:-python}
mkdir -p runs
cd model
$PY etape3_pretrain_reconstruction.py --sortie "$SORTIE" --device "$DEVICE" --epoques "${EPOQUES_MAE:-20}"
$PY etape3_cnn_zones.py --tache CN_AD --plis 0,1,2,3,4 --device "$DEVICE" --sortie "$SORTIE" \
    --init "../data/features/$SORTIE/pretrain_encodeur.pt"
$PY etape6_entrainement.py --nom "$NOM" --cnn "$SORTIE" --tache CN_AD --device "$DEVICE"
$PY etape6_evaluation.py --nom "$NOM"
