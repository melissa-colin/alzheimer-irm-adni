#!/usr/bin/env bash
# Refait tout ce que cite le rapport, depuis la racine du dépôt :
#   bash experiences/tout.sh cuda:0                 # tout, dans l'ordre
#   bash experiences/tout.sh cuda:1 resnet          # une seule partie (pour occuper deux GPU)
# Parties : modeles, resnet, selecteur, explicabilite, test_fort, variance. selecteur,
# explicabilite et test_fort ont besoin de modeles ; test_fort a besoin d'explicabilite.
# Un run déjà évalué (runs/<nom>/resultats.json) est sauté : on peut relancer après une coupure.
set -euo pipefail
DEVICE=${1:-cuda:0}
PARTIES=${2:-"modeles resnet selecteur explicabilite test_fort variance"}
PY=${PY:-python}

run() {   # nom tache cnn [options de train.py] : entraîne puis évalue
  local nom=$1 tache=$2 cnn=$3; shift 3
  [ -f "runs/$nom/resultats.json" ] && return
  echo "== $(date +%H:%M) $nom"
  $PY train.py --nom "$nom" --tache "$tache" --cnn "$cnn" --device "$DEVICE" "$@" < /dev/null
  $PY eval.py --nom "$nom" > /dev/null
}

graines() {   # base premier tache cnn [options] : 4 graines de têtes de plus (CNN gardé), puis l'ensemble des 5
  local base=$1 premier=$2 tache=$3 cnn=$4; shift 4
  for g in 1 2 3 4; do run "${base}_g$g" "$tache" "$cnn" --sans-cnn --graine "$g" "$@"; done
  $PY eval.py --nom "$premier" "${base}_g1" "${base}_g2" "${base}_g3" "${base}_g4" --sortie "${base}_ens5" > /dev/null
}

for partie in $PARTIES; do case $partie in
  modeles)        # CNN origine + têtes, graine 42, puis 4 graines de têtes
    run v1 CN_AD notre_cnn
    graines v1 v1 CN_AD notre_cnn
    run o4_zero ordinal cnn_ord
    graines o4 o4_zero ordinal cnn_ord ;;
  resnet)         # CNN resnet_bn de la PR #1
    run rn_g42 CN_AD cnn_resnet_bn --archi resnet_bn
    graines rn rn_g42 CN_AD cnn_resnet_bn
    run o5_g42 ordinal cnn_ord_resnet --archi resnet_bn
    graines o5 o5_g42 ordinal cnn_ord_resnet ;;
  selecteur)      # sélecteur guidé par le grading du CNN, et sélecteur sans a priori
    for v in "grading --score grading" "libre --selecteur libre"; do
      set -- $v
      run "v1_$1_g42" CN_AD notre_cnn --sans-cnn "$2" "$3"
      graines "v1_$1" "v1_$1_g42" CN_AD notre_cnn "$2" "$3"
      run "o4_$1_g42" ordinal cnn_ord --sans-cnn "$2" "$3"
      graines "o4_$1" "o4_$1_g42" ordinal cnn_ord "$2" "$3"
    done ;;
  explicabilite)  # toutes les méthodes sur le test et sur la validation, consensus, grading par zone
    for nom in v1 o4_zero; do
      [ -f "runs/$nom/explicabilite/consensus.csv" ] || $PY explain.py --nom "$nom" --groupe --device "$DEVICE"
      [ -f "runs/$nom/explicabilite_val/consensus.csv" ] ||
        $PY explain.py --nom "$nom" --groupe --partie val --device "$DEVICE"
      $PY experiences/grading_zones.py "$nom"
    done ;;
  test_fort)      # réentraîner sans les zones sûres, contre des zones au hasard
    for r in v1:CN_AD:notre_cnn o4_zero:ordinal:cnn_ord; do
      IFS=: read -r nom tache cnn <<< "$r"
      $PY experiences/zones_test_fort.py "$nom" explicabilite | while read -r cas zones; do
        run "${nom}_sans_$cas" "$tache" "$cnn" --sans-cnn --exclure "$zones"
      done
      $PY experiences/zones_test_fort.py "$nom" explicabilite_val | while read -r cas zones; do
        for g in 42 1 2; do run "${nom}_val_sans_${cas}_g$g" "$tache" "$cnn" --sans-cnn --exclure "$zones" --graine "$g"; done
      done
    done ;;
  variance)       # variance du CNN lui-même : 2 autres graines de CNN par architecture (CN/AD)
    for a in origine resnet_bn; do
      for s in 1 2; do
        run "cg_${a}_s$s" CN_AD "cnn_${a}_s$s" --archi "$a" --graine $((100 + s))
        for g in 1 2 3 4; do run "cg_${a}_s${s}_g$g" CN_AD "cnn_${a}_s$s" --sans-cnn --graine "$g"; done
      done
    done ;;
esac; done
$PY experiences/bilan.py > /dev/null
echo "== fini : experiences/bilan.md"
