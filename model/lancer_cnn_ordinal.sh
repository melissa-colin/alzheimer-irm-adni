#!/usr/bin/env bash
# CNN des zones entraîné sur les 4 classes ordonnées (CN < sMCI < pMCI < AD), puis sélecteur +
# transformer + têtes ordinales sur ses features, puis évaluation. Même plis, même test.
#   ajusté depuis le CNN CN/AD :  bash model/lancer_cnn_ordinal.sh o3_ft cnn_ord_ft cuda:0 ft
#   depuis zéro :                 bash model/lancer_cnn_ordinal.sh o4_zero cnn_ord cuda:0 zero
set -euo pipefail
NOM=$1
SORTIE=$2
DEVICE=${3:-cuda:0}
DEPART=${4:-ft}
PY=${PY:-python}
mkdir -p runs
cd model
if [ "$DEPART" = ft ]; then
    $PY etape3_cnn_zones.py --tache ordinal --device "$DEVICE" --sortie "$SORTIE" --lr 1e-4 \
        --epoques 40 --patience 10 --init "../data/features/notre_cnn/encodeur_pli{pli}.pt"
else
    $PY etape3_cnn_zones.py --tache ordinal --device "$DEVICE" --sortie "$SORTIE"
fi
$PY etape6_entrainement_ordinal.py --nom "$NOM" --cnn "$SORTIE" --device "$DEVICE"
$PY etape6_evaluation_ordinal.py --nom "$NOM"
