# Archive du rendu : le code suivi par git + le PDF du rapport (sans docs/ ni ce script)
git archive --format=zip --prefix=alzheimer-irm-adni/ --add-file=docs/rapport/rapport.pdf -o alzheimer-irm-adni.zip HEAD
unzip -l alzheimer-irm-adni.zip | tail -1
