#!/usr/bin/env bash
# Toutes les explications d'un run de model/, puis le consensus.
#   tmux new -s expl 'bash explicabilite/lancer_explicabilite.sh v1 cuda:0 2>&1 | tee runs/expl_v1.log'
set -euo pipefail
NOM=$1
DEVICE=${2:-cuda:0}
PY=${PY:-python}
cd "$(dirname "$0")"
$PY 01_selecteur.py --nom "$NOM" --device "$DEVICE"
$PY 02_transformer.py --nom "$NOM" --device "$DEVICE"
$PY 03_zones_features.py --nom "$NOM" --device "$DEVICE"
$PY 04_voxels.py --nom "$NOM" --device "$DEVICE"
$PY 04_voxels.py --nom "$NOM" --device "$DEVICE" --aleatoire --max_sujets 30
$PY 05_consensus.py --nom "$NOM"
$PY 06_figures_methodes.py --nom "$NOM"
