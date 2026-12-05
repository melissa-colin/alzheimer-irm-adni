#!/usr/bin/env bash
# Archive du rendu (pour Thor) : tout ce qui est suivi par git, donc le code, le rapport et
# les slides en PDF et les résultats chiffrés, sans données ni poids.
#   bash archive.sh            -> alzheimer-irm-adni.zip
set -euo pipefail
cd "$(dirname "$0")"
git archive --format=zip --prefix=alzheimer-irm-adni/ -o alzheimer-irm-adni.zip HEAD
unzip -l alzheimer-irm-adni.zip | tail -1
