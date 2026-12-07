# Soutenance du 7 décembre (11h00, 15 min + questions)

Les chiffres sont ceux des modèles finaux (tête « avec », utilisée à l'inférence), mis à jour avec les résultats de la nuit du 6 au 7 décembre. Le test fort est une moyenne de 2 seeds.

Les notes de chaque slide sont dans `soutenance.tex`, en commentaires `% NOTE (durée, orateur)`. Une idée par slide : on ne lit pas les slides, on suit le schéma ou le tableau.

## Répartition

| Orateur | Slides | Contenu | Durée | Fin à |
|---|---|---|---|---|
Numéros affichés en bas à droite (la page de titre n'est pas comptée). Proposition, à ajuster entre vous :

| Orateur | Slides | Contenu | Durée | Fin à |
|---|---|---|---|---|
| Mélissa | titre, 1 et 2 | les 4 stades et les données, prétraitement | 2:15 | 2:15 |
| Noé | 3 à 6 | modèle en entier, zoom CNN et sélecteur, zoom tokens et CLS, tête et entraînement | 4:30 | 6:45 |
| Aïche | 7 | les dix méthodes d'explicabilité | 1:00 | 7:45 |
| Manal | 8 | résultats et état de l'art | 1:15 | 9:00 |
| Aïche | 9 à 11 | zones du modèle, accord entre méthodes, test fort | 3:00 | 12:00 |
| Manal | 12 et 13 | ablation, conclusion et suite, questions | 2:15 | 14:15 |

Les résultats (8) tombent entre les méthodes et les zones, d'où le passage de relais au milieu de l'explicabilité. Il reste environ 45 s de marge. Chaque slide a un bandeau en bas : c'est la phrase à dire en dernier avant de passer à la suivante.

## Transitions

- **Mélissa → Noé** (après le prétraitement) : « On a donc 113 zones et un score par zone ; Noé va montrer comment le modèle s'en sert. »
- **Noé → Aïche** (après l'entraînement) : « Aïche va montrer comment on explique ses décisions. »
- **Aïche → Manal** (après les méthodes) : « Avant de regarder les zones, Manal va montrer où se place le modèle. »
- **Manal → Aïche** (après les résultats) : « Aïche va montrer sur quelles zones il se décide. »
- **Aïche → Manal** (après le test fort) : « Manal va montrer ce que chaque partie apporte. »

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
   - Résultat : kappa pondéré 0,675 ± 0,012, BA4 0,487 ± 0,006, 85 à 88 % des prédictions exactes ou à un stade près.

4. **Pourquoi deux têtes si on n'en utilise qu'une ?**
   - Seule la tête « avec » (image + âge et sexe) sert à prédire.
   - La tête « sans » n'est utile qu'à l'entraînement : elle oblige le modèle à tirer l'information de l'image, sinon il pourrait surtout s'appuyer sur l'âge, très lié au stade.
   - L'ablation « une seule tête » : même niveau en CN/AD (AUC 0,92) et en sMCI/pMCI, un peu moins bien en 4 stades (BA4 0,47 contre 0,49), avec une seule seed.

5. **Vos résultats sont-ils stables ?**
   - CN/AD sur 5 seeds : AUC de test 0,911 ± 0,010, BA 0,860 ± 0,020.
   - 4 stades : BA4 0,487 ± 0,006, kappa 0,675 ± 0,012.
   - Avec 84 sujets de test en CN/AD, l'intervalle de confiance de la BA fait environ ± 0,08 : une différence de 0,01 entre deux modèles ne veut rien dire sans répétitions.

6. **Comment avez-vous choisi k ?**
   - Sur la validation : k = 16 en CN/AD (AUC 0,914, BA 0,824 en validation, contre 0,909 et 0,785 pour k = 24), 24 en 4 stades.
   - Ablation de bout en bout : peu de différence entre 8 et 24 zones, un peu moins bien à 48.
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
   - CN/AD : nous 0,86 / 0,91 (BA / AUC) ; AXIAL 0,84 / 0,95 ; CNN de Wen sur les hippocampes 0,87 / 0,93 ; HOPE 0,76 / 0,85.
   - sMCI/pMCI : nous 0,67 / 0,72 ; Wen hippocampes 0,66 / 0,74 ; AXIAL 0,65 / 0,68 ; HOPE 0,59 / 0,63.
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
    - Sans les scores des zones : AUC CN/AD 0,88 au lieu de 0,91, BA4 0,41 au lieu de 0,49.

12. **Pourquoi entraîner tout le modèle ensemble ?**
    - Après le CNN seul, tout le modèle est entraîné ensemble, le CNN repartant de ses poids : il apprend ce qui sert au transformer.
    - Par rapport au CNN gelé : surtout en 4 stades (BA4 0,49 contre 0,46). Tout depuis zéro, sans pré-entraîner le CNN : moins bien en CN/AD (BA 0,83) et en 4 stades (BA4 0,44).
    - C'est possible parce que seules les k zones gardées passent dans le CNN, ce qui tient dans la mémoire du GPU.
