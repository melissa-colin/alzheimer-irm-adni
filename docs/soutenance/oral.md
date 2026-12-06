# Soutenance du 7 décembre (11h00, 15 min + questions)

Les chiffres sont ceux des modèles finaux (tête « avec », utilisée à l'inférence). Ceux en rouge dans les slides seront mis à jour avec les résultats de la nuit du 6 au 7 décembre.

Les notes de chaque slide sont dans `soutenance.tex`, en commentaires `% NOTE (durée, orateur)`. Une idée par slide : on ne lit pas les slides, on suit le schéma ou le tableau.

## Répartition

| Orateur | Slides | Contenu | Durée | Fin à |
|---|---|---|---|---|
| Mélissa | 1 à 4 | titre, les 4 stades, données, zones | 3:00 | 3:00 |
| Noé | 5 à 9 | modèle en entier, zoom CNN et sélecteur, zoom tokens et CLS, tête ordinale et entraînement, résultats | 6:00 | 9:00 |
| Aïche | 10 à 12 | ablation, vote des méthodes, zones sûres et grading | 3:30 | 12:30 |
| Manal | 13 à 15 | test fort, conclusion, questions | 2:15 | 14:45 |

Il reste environ 15 s de marge sur les 15 min : l'architecture est la partie la plus détaillée. Chaque slide a un bandeau en bas : c'est la phrase à dire en dernier avant de passer à la suivante.

## Transitions

- **Mélissa → Noé** (après les zones) : « On a donc 113 zones et un score par zone ; Noé va montrer comment le modèle s'en sert. »
- **Noé → Aïche** (après les résultats) : « Aïche va montrer ce que chaque partie du modèle apporte, puis comment on l'explique. »
- **Aïche → Manal** (après les zones sûres) : « Manal va montrer comment on vérifie que ces zones comptent vraiment. »

## Questions probables du jury

Les chiffres sont ceux de la tête « avec » (moyenne de 5 seeds). [à compléter] : résultats de la nuit.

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
   - L'ablation « une seule tête » mesure son effet : [à compléter].

5. **Vos résultats sont-ils stables ?**
   - CN/AD sur 5 seeds : AUC de test 0,911 ± 0,010, BA 0,860 ± 0,020.
   - 4 stades : BA4 0,487 ± 0,006, kappa 0,675 ± 0,012.
   - Avec 84 sujets de test en CN/AD, l'intervalle de confiance de la BA fait environ ± 0,08 : une différence de 0,01 entre deux modèles ne veut rien dire sans répétitions.

6. **Comment avez-vous choisi k ?**
   - Sur la validation : k = 16 en CN/AD (AUC 0,914, BA 0,824 en validation, contre 0,909 et 0,785 pour k = 24), 24 en 4 stades.
   - Choisir k automatiquement, ou des zones différentes selon le patient, est une piste.

7. **L'attention, ce n'est pas une explication ?**
   - Pas à elle seule (Jain et Wallace 2019) : c'est pour ça qu'on fait voter 8 méthodes.
   - Les méthodes de décision s'accordent à 0,93–0,99 en CN/AD et 0,91–0,97 en 4 stades (Spearman) ; l'attention brute s'en écarte (0,25–0,68).
   - On vérifie aussi par un test fort : réentraîner sans les zones.

8. **Les zones de l'atlas sont-elles au bon endroit chez chaque patient ?**
   - Pas exactement : l'atlas est le même pour tous et les ventricules grossissent avec la maladie.
   - C'est pour ça que le noyau caudé ressort dans les cartes de différence : il borde les ventricules.
   - Le sélecteur garde le caudé, les ventricules et le putamen pour tous les sujets, mais les méthodes les classent bas : la décision s'appuie sur l'hippocampe et l'amygdale.

9. **Comment vous situez-vous par rapport à la littérature ?**
   - CN/AD : BA 0,86, au-dessus d'un CNN 3D sur le cerveau entier (0,82), proche des méthodes par patchs (0,87 à 0,89), sous les meilleures (0,92–0,93, en accuracy simple).
   - 4 stades : BA4 0,49, contre 0,47 pour le seul travail comparable (Li et al. 2017).
   - sMCI/pMCI : BA 0,67, contre 0,69 à 0,83 ; les meilleurs sont entraînés ou ajustés sur les MCI.
   - Attention : ces chiffres publiés sont sur d'autres sujets d'ADNI et d'autres découpages ; ordre de grandeur seulement. [à compléter : méthodes refaites sur notre découpage]

10. **Vos explications sont-elles fidèles au modèle ?**
    - Contrôle avec un modèle aux poids aléatoires : sa carte IG corrèle à 0,76 (CN/AD) et 0,70 (4 stades) avec la vraie. Le détail au voxel est donc à prendre avec prudence ; le classement par zones est plus fiable.
    - Le grading par zone (ante hoc) s'accorde avec le vote : Spearman 0,71 (CN/AD) et 0,60 (4 stades).
    - Test fort, zones sûres trouvées sur la validation : [à compléter].

11. **À quoi sert le sélecteur ?**
    - Il garde 16 zones sur 113 en CN/AD et 24 en 4 stades ; les autres ont une influence exactement nulle : c'est une garantie par construction.
    - Il dépend peu du patient : il garde presque les mêmes zones pour tous.
    - Sans les scores des zones : [à compléter].

12. **Pourquoi entraîner tout le modèle ensemble ?**
    - Après le CNN seul, tout le modèle est entraîné ensemble, le CNN repartant de ses poids : il apprend ce qui sert au transformer.
    - Gain par rapport au CNN gelé, et entraînement depuis zéro : [à compléter].
    - C'est possible parce que seules les k zones gardées passent dans le CNN, ce qui tient dans la mémoire du GPU.
