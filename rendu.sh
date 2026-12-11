#!/bin/bash
# Prépare l'archive du rendu : code, README, requirements, découpage des sujets, rapport et présentation.
#   bash rendu.sh            -> rendu_alzheimer_irm.tgz
set -e
cd "$(dirname "$0")"
nom=rendu_alzheimer_irm
fichiers="config.py donnees.py pretraitement.py modele.py train.py predire.py expliquer.py
README.md requirements.txt data/split/split_adni.txt docs/rapport/rapport.pdf docs/soutenance/soutenance.pdf"
for f in $fichiers; do [ -f "$f" ] || { echo "manquant : $f"; exit 1; }; done
rm -rf "/tmp/$nom" && mkdir -p "/tmp/$nom"
cp --parents $fichiers "/tmp/$nom/"
tar czf "$nom.tgz" -C /tmp "$nom"
rm -rf "/tmp/$nom"
echo "$nom.tgz :"
tar tzf "$nom.tgz"
