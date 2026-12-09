# Soutenance du 7 décembre (11h00, 15 min + questions)

Les chiffres sont ceux des modèles finaux (tête « avec », utilisée à l'inférence), mis à jour avec les résultats de la nuit du 6 au 7 décembre. Le test fort est une moyenne de 2 seeds.

Les notes de chaque slide sont dans `soutenance.tex`, en commentaires `% NOTE (durée, orateur)`. Une idée par slide : on ne lit pas les slides, on suit le schéma ou le tableau.

## Répartition

| Orateur | Slides | Contenu | Durée | Fin à |
|---|---|---|---|---|
Numéros affichés en bas à droite (la page de titre et les 5 slides de partie ne sont pas comptées). Proposition, à ajuster entre vous :

| Orateur | Partie | Slides | Contenu | Durée | Fin à |
|---|---|---|---|---|---|
| Mélissa | Données | titre, 1 et 2 | les 4 stades et les données, prétraitement | 2:15 | 2:15 |
| Noé | Modèle | 3 à 7 | modèle en entier, zoom sélecteur, zoom CNN (blocs résiduels), zoom tokens et CLS, tête et entraînement | 4:45 | 7:00 |
| Manal | Résultats | 8 et 9 | état de l'art réentraîné sur nos données, ablation | 2:15 | 9:15 |
| Aïche | Explicabilité et conclusion | 10 à 14 | les dix méthodes, zones du modèle, accord, test fort, conclusion | 5:15 | 14:30 |

Les slides de partie se passent en 2 à 3 secondes : c'est le moment du passage de relais. Il reste environ 30 s de marge. Chaque slide a un bandeau en bas : c'est la phrase à dire en dernier avant de passer à la suivante.

## Transitions

- **Mélissa → Noé** (après le prétraitement) : « On a donc 113 zones et un score par zone ; Noé va montrer comment le modèle s'en sert. »
- **Noé → Manal** (après l'entraînement) : « Manal va montrer ce que ça donne face à l'état de l'art, et ce que chaque partie apporte. »
- **Manal → Aïche** (après l'ablation) : « Aïche va montrer sur quoi le modèle se décide, et comment on le vérifie. »

## Questions probables du jury

Les chiffres sont ceux de la tête « avec » (moyenne de 5 seeds pour les modèles finaux, 1 seed pour les variantes de l'ablation).

1. **Comment évitez-vous la fuite de données ?**
   - Une IRM par sujet ; le découpage est fait par sujet.
   - Tout ce qui utilise les labels est calculé sur l'entraînement de chaque fold : cartes de différence, scores des zones, normalisations.
   - Tous les choix se font sur la validation ; le test n'est lu qu'à la fin.

2. **Pourquoi l'accuracy équilibrée et pas l'accuracy ?**
   - Les classes sont déséquilibrées : 46 CN contre 38 AD, et seulement 26 sMCI dans le test à 4 stades.
   - La BA moyenne la sensibilité de chaque classe ; le hasard vaut 0,5 en binaire et 0,25 en 4 stades.

3. **Pourquoi une tête ordinale ?**
   - Les stades sont ordonnés (CN < sMCI < pMCI < AD).
   - Une seule tête pour les deux tâches : un score de gravité et des seuils appris (1 en CN/AD, 3 en 4 stades), comme CORAL. Une erreur d'un stade coûte moins qu'une erreur de trois.
   - Résultat : kappa pondéré 0,679 ± 0,003, BA4 0,494 ± 0,006, 88 % des prédictions exactes ou à un stade près.

4. **Pourquoi deux têtes si on n'en utilise qu'une ?**
   - Seule la tête « avec » (image + âge et sexe) sert à prédire.
   - La tête « sans » n'est utile qu'à l'entraînement : elle oblige le modèle à tirer l'information de l'image, sinon il pourrait surtout s'appuyer sur l'âge, très lié au stade.
   - L'ablation « une seule tête » (5 seeds) : un peu moins bien en CN/AD (AUC 0,91 contre 0,93) et en AUC sMCI/pMCI (0,70 contre 0,72), même niveau en 4 stades (BA4 0,50 contre 0,49). La tête « sans » permet aussi de prédire quand l'âge et le sexe manquent.

5. **Vos résultats sont-ils stables ?**
   - CN/AD sur 5 seeds : AUC de test 0,929 ± 0,005, BA 0,869 ± 0,007.
   - 4 stades : BA4 0,494 ± 0,006, kappa 0,679 ± 0,003.
   - Avec 84 sujets de test en CN/AD, l'intervalle de confiance de la BA fait environ ± 0,08 : une différence de 0,01 entre deux modèles ne veut rien dire sans répétitions.

6. **Comment avez-vous choisi k ?**
   - k = 16 en CN/AD, 24 en 4 stades.
   - Ablation de bout en bout (5 seeds, test) : en CN/AD les écarts entre 8, 16, 24 et 48 restent dans le bruit ; en 4 stades, k = 24 donne le meilleur kappa (0,675) et la meilleure AUC sMCI/pMCI (0,72).
   - Choisir k pour chaque patient est une piste (les zones, elles, sont déjà choisies pour chaque patient).

7. **L'attention, ce n'est pas une explication ?**
   - Pas à elle seule (Jain et Wallace 2019) : c'est pour ça qu'on fait voter 8 méthodes.
   - Chaque méthode de 4 à 10 a un accord moyen de 0,81 à 0,88 avec les autres (Spearman, CN/AD) ; l'attention brute seulement 0,42 (0,53 en 4 stades).
   - On vérifie aussi par un test fort : réentraîner sans les zones.

8. **Les zones de l'atlas sont-elles au bon endroit chez chaque patient ?**
   - Pas exactement : l'atlas est le même pour tous et les ventricules grossissent avec la maladie.
   - C'est pour ça que le noyau caudé ressort dans les cartes de différence : il borde les ventricules.
   - Le sélecteur garde le caudé, les ventricules et le putamen pour tous les sujets, mais les méthodes les classent bas : la décision s'appuie sur l'hippocampe et l'amygdale.

9. **Comment vous situez-vous par rapport à la littérature ?**
   - Toutes les méthodes du tableau ont été réentraînées sur notre découpage et nos IRM.
   - CN/AD : nous 0,87 / 0,93 (BA / AUC) ; AXIAL 0,84 / 0,95 ; CNN de Wen sur les hippocampes 0,87 / 0,93 ; HOPE 0,76 / 0,85.
   - sMCI/pMCI : nous 0,68 / 0,72 ; Wen hippocampes 0,66 / 0,74 ; AXIAL 0,65 / 0,68 ; HOPE 0,59 / 0,63.
   - 4 stades : nous BA4 0,49, kappa 0,68 ; Li et al. 0,47 / 0,69 ; HOPE 0,39 / 0,58.
   - Aucune méthode ne gagne partout. Notre apport : 4 stades dans un seul modèle, et une décision sur k zones nommées, expliquée et vérifiée.
   - Les chiffres publiés sont plus hauts, mais sur d'autres sujets et d'autres découpages.

10. **Vos explications sont-elles fidèles au modèle ?**
    - Contrôle avec un modèle aux poids aléatoires : sa carte IG corrèle à 0,76 (CN/AD) et 0,70 (4 stades) avec la vraie. Le détail au voxel est donc à prendre avec prudence ; le classement par zones est plus fiable.
    - Le grading par zone (ante hoc) s'accorde avec le vote : Spearman 0,71 (CN/AD) et 0,60 (4 stades).
    - Test fort, zones sûres trouvées sur la validation : les retirer coûte −0,064 d'AUC en validation (CN/AD), contre −0,014 au hasard et −0,031 sans les zones des cartes ; en 4 stades, −0,052 de kappa contre −0,029 et −0,040 (moyenne de 2 seeds). Au test, les écarts restent dans le bruit : le modèle compense avec des zones voisines.

11. **À quoi sert le sélecteur ?**
    - Il garde 16 zones sur 113 en CN/AD et 24 en 4 stades ; les autres ont une influence exactement nulle : c'est une garantie par construction.
    - Il dépend peu du patient : il garde presque les mêmes zones pour tous.
    - Sans les scores des zones : AUC CN/AD 0,90 au lieu de 0,93, BA4 0,40 au lieu de 0,49.

12. **Pourquoi entraîner tout le modèle ensemble ?**
    - Après le CNN seul, tout le modèle est entraîné ensemble, le CNN repartant de ses poids : il apprend ce qui sert au transformer.
    - Par rapport au CNN gelé : surtout en 4 stades (BA4 0,49 contre 0,46). Tout depuis zéro, sans pré-entraîner le CNN : pareil en CN/AD, mais nettement moins bien en 4 stades (BA4 0,33, kappa 0,47).
    - C'est possible parce que seules les k zones gardées passent dans le CNN, ce qui tient dans la mémoire du GPU.
