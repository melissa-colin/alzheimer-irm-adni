#!/usr/bin/env bash
# Expériences complémentaires (depuis la racine du dépôt, sur deepeirb) :
#   1. variance d'une graine à l'autre et ensemble de 5 graines (têtes seules, CNN gardé) ;
#   2. test fort : réentraîner sans les zones sûres, comparé à autant de zones au hasard ;
#   3. CNN resnet_bn (PR #1) sur la tâche ordinale ;
#   4. sélecteur initialisé par le grading du CNN (--score grading) au lieu des cartes de différence ;
#   5. variance du CNN lui-même : origine et resnet_bn réentraînés avec 2 autres graines ;
#   6. test fort avec les zones sûres trouvées sur la validation (et non le test), 3 graines ;
#   7. sélecteur libre (sans le terme a priori).
#   bash experiences/lancer.sh graines cuda:0 ; bash experiences/lancer.sh test_fort cuda:0 ; bash experiences/lancer.sh resnet cuda:1
set -euo pipefail
QUOI=$1
DEVICE=${2:-cuda:0}
PY=${PY:-python}
entrainer() {  # nom tache cnn [options...]
  local nom=$1 tache=$2 cnn=$3; shift 3
  [ -f "runs/$nom/resultats.json" ] && { echo "== $nom déjà fait"; return; }
  echo "== $(date +%H:%M) $nom"
  $PY train.py --nom "$nom" --tache "$tache" --cnn "$cnn" --archi origine --sans-cnn --device "$DEVICE" "$@"
  $PY eval.py --nom "$nom" > /dev/null
}
case $QUOI in
  graines)
    for g in 1 2 3 4; do
      entrainer "v1_g$g" CN_AD notre_cnn --graine "$g"
      entrainer "o4_g$g" ordinal cnn_ord --graine "$g"
    done
    $PY eval.py --nom v1 v1_g1 v1_g2 v1_g3 v1_g4 --sortie v1_ens5
    $PY eval.py --nom o4_zero o4_g1 o4_g2 o4_g3 o4_g4 --sortie o4_ens5 ;;
  test_fort)
    for run in v1:CN_AD:notre_cnn o4_zero:ordinal:cnn_ord; do
      IFS=: read -r nom tache cnn <<< "$run"
      $PY experiences/zones_test_fort.py "$nom" | while read -r cas zones; do
        entrainer "${nom}_sans_${cas}" "$tache" "$cnn" --exclure "$zones"
      done
    done ;;
  grading)
    for g in 42 1 2 3 4; do
      entrainer "v1_grading_g$g" CN_AD notre_cnn --graine "$g" --score grading
      entrainer "o4_grading_g$g" ordinal cnn_ord --graine "$g" --score grading
    done
    $PY eval.py --nom v1_grading_g42 v1_grading_g1 v1_grading_g2 v1_grading_g3 v1_grading_g4 --sortie v1_grading_ens5
    $PY eval.py --nom o4_grading_g42 o4_grading_g1 o4_grading_g2 o4_grading_g3 o4_grading_g4 --sortie o4_grading_ens5 ;;
  cnn_graines)
    for archi in origine resnet_bn; do
      for s in 1 2; do
        cnn="cnn_${archi}_s$s"
        [ -f "data/features/$cnn/features_pli4.npz" ] || {
          echo "== $(date +%H:%M) CNN $cnn"
          $PY train.py --nom "cg_${archi}_s${s}_g$s" --tache CN_AD --cnn "$cnn" --archi "$archi" --graine "$s" --device "$DEVICE"
          $PY eval.py --nom "cg_${archi}_s${s}_g$s" > /dev/null; }
        for g in 42 1 2 3 4; do [ "$g" = "$s" ] || entrainer "cg_${archi}_s${s}_g$g" CN_AD "$cnn" --graine "$g"; done
      done
    done ;;
  test_fort_val)
    for run in v1:CN_AD:notre_cnn o4_zero:ordinal:cnn_ord; do
      IFS=: read -r nom tache cnn <<< "$run"
      [ -f "runs/$nom/explicabilite_val/consensus.csv" ] || $PY explain.py --nom "$nom" --groupe --partie val --device "$DEVICE"
      $PY experiences/zones_test_fort.py "$nom" 3 explicabilite_val | while read -r cas zones; do
        for g in 42 1 2; do entrainer "${nom}_val_sans_${cas}_g$g" "$tache" "$cnn" --exclure "$zones" --graine "$g"; done
      done
    done ;;
  libre)
    for g in 42 1 2 3 4; do
      entrainer "v1_libre_g$g" CN_AD notre_cnn --graine "$g" --selecteur libre
      entrainer "o4_libre_g$g" ordinal cnn_ord --graine "$g" --selecteur libre
    done
    $PY eval.py --nom v1_libre_g42 v1_libre_g1 v1_libre_g2 v1_libre_g3 v1_libre_g4 --sortie v1_libre_ens5
    $PY eval.py --nom o4_libre_g42 o4_libre_g1 o4_libre_g2 o4_libre_g3 o4_libre_g4 --sortie o4_libre_ens5 ;;
  resnet_pr)   # CNN resnet_bn CN/AD de la PR (poids reçus), mêmes têtes et graines que v1
    [ -f data/features/cnn_resnet_bn/features_pli4.npz ] || $PY experiences/exporter_features.py cnn_resnet_bn
    for g in 42 1 2 3 4; do entrainer "rn_g$g" CN_AD cnn_resnet_bn --graine "$g"; done
    $PY eval.py --nom rn_g42 rn_g1 rn_g2 rn_g3 rn_g4 --sortie rn_ens5 ;;
  resnet)
    [ -f runs/o5_resnet/resultats.json ] || {
      $PY train.py --nom o5_resnet --tache ordinal --cnn cnn_ord_resnet --archi resnet_bn --device "$DEVICE"
      $PY eval.py --nom o5_resnet > /dev/null; } ;;
esac
echo "== fini $QUOI"
