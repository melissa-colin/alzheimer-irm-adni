# Prétraitement

Ce dossier contient le code qui part des IRM de `data/adni/` et produit les
données utilisées pour l'entraînement. Les sorties vont dans `data/` (jamais
dans git).

À faire ici :
- retirer le crâne (IRM × masque du cerveau) ;
- recadrer autour du cerveau et normaliser les intensités ;
- extraire les zones du cerveau choisies (masques d'atlas) ;
- calculer les cartes de différence entre classes, sur le train seul.
