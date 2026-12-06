# Soutenance du 7 décembre (11h00, 15 min + questions)

Les chiffres sont ceux des modèles finaux (CN/AD : `cn_ad`, 4 stades : `stades`), entraînés de bout en bout.

Les notes de chaque slide sont dans `soutenance.tex`, en commentaires `% NOTE (durée, orateur)`.

## Répartition

| Orateur | Slides | Contenu | Durée | Fin à |
|---|---|---|---|---|
| Mélissa | 1 à 4 | titre, problème, données et protocole, prétraitement | 3:45 | 3:45 |
| Noé | 5 à 7 | modèle, CN contre AD, 4 stades | 4:00 | 7:45 |
| Aïche | 8 à 12 | comparaison des CNN (son CNN resnet_bn), ablation, 10 méthodes post hoc, zones sûres, explication ante hoc | 4:45 | 12:30 |
| Manal | 13 à 16 | test fort, commandes et rapport patient, limites, résumé | 2:30 | 15:00 |

Détail de Manal : test fort 1:00, commandes et rapport patient 0:15, limites 0:45, résumé 0:30. La démo des commandes est réduite à 15 s (on montre la figure du rapport) pour laisser 45 s à l'ablation ; le PDF complet d'un sujet se montre aux questions.

## Transitions

- **Mélissa → Noé** (après le prétraitement) : « On a donc 113 zones et un score par zone ; Noé va montrer comment le modèle s'en sert. »
- **Noé → Aïche** (après les 4 stades) : « Le CNN des zones est une brique qu'on peut changer ; Aïche a testé une autre architecture, celle du modèle final à 4 stades. »
- **Aïche → Manal** (après l'ante hoc) : « Deux familles de méthodes désignent les mêmes zones ; Manal va montrer comment on vérifie qu'elles comptent. »

## Questions probables du jury

1. **Comment évitez-vous la fuite de données ?**
   - Le découpage se fait par sujet, un examen par sujet, et il est commun à tout le groupe.
   - Tout ce qui utilise les labels est calculé sur le train de chaque fold : cartes de différence, scores des zones, normalisations.
   - Le test n'est lu qu'à l'évaluation finale.

2. **Pourquoi l'accuracy équilibrée et pas l'accuracy ?**
   - Les classes sont déséquilibrées : 46 CN contre 38 AD, et 26 sMCI dans le test à 4 classes.
   - La BA moyenne la sensibilité de chaque classe, et le hasard vaut toujours 0,5 en binaire et 0,25 à 4 classes.

3. **Pourquoi une tête ordinale ?**
   - Les stades sont ordonnés (CN < sMCI < pMCI < AD).
   - Un score de gravité et 3 seuils ordonnés (style CORAL) punissent moins une erreur d'un stade qu'une erreur de trois.
   - Résultat (5 seeds) : kappa quadratique 0,675 ± 0,012 (0,659 sans âge/sexe), BA4 0,487, et 85 à 88 % des prédictions exactes ou à un stade près.

4. **Vos résultats sont-ils stables ?**
   - Sur 5 seeds, l'écart-type est de 0,004 en AUC de validation CN/AD et de 0,037 en BA de test : la BA dépend du seuil à 0,5.
   - CN/AD : AUC de test 0,899 ± 0,006, BA 0,822 ± 0,037 (de 0,76 à 0,88 selon la seed). La seed 42 donne 0,843 ; c'est pour ça qu'on donne la moyenne des seeds.
   - Variance du CNN lui-même : on a entraîné 3 CNN de chaque architecture ; deux CNN de même architecture diffèrent jusqu'à 0,019 d'AUC de validation, autant que l'écart entre architectures.

5. **Pourquoi choisir sur la validation alors que le test est meilleur ailleurs ?**
   - Avec 84 à 144 sujets de test, les IC font environ ±0,08.
   - Choisir sur le test le rendrait optimiste.
   - Exemple : en CN/AD, k = 8 donne la meilleure BA de test (0,872 contre 0,822), mais pas la meilleure validation : on a gardé k = 16, choisi sur la validation.

6. **L'attention, ce n'est pas une explication ?**
   - Non, à elle seule (Jain et Wallace 2019). C'est pour ça qu'on compare 10 méthodes post hoc.
   - Occlusion, Integrated Gradients sur les vecteurs et IG au voxel s'accordent à 0,82–0,98 en CN/AD et 0,93–0,97 en 4 stades (Spearman). L'attention brute s'en écarte pour le modèle à 4 stades (0,27–0,68).
   - On vérifie aussi par un test fort : réentraîner sans les zones.

7. **Les images sont seulement alignées sur une même grille : les zones sont-elles au bon endroit ?**
   - Non, pas exactement : l'atlas est le même pour tous et les ventricules grossissent.
   - On l'a mesuré : le noyau caudé ressort dans les cartes de différence parce qu'il borde les ventricules.
   - Le sélecteur garde le caudé, les ventricules et le putamen pour tous les sujets, mais les méthodes les classent bas : la décision s'appuie sur l'hippocampe et l'amygdale. Un alignement non linéaire, plus précis, est la première amélioration à faire.

8. **Comment vous situez-vous par rapport à la littérature ?** (en BA, chiffres vérifiés dans les articles)
   - CN/AD : 0,822 ± 0,037, contre 0,86–0,88 pour les CNN 3D de Wen et al. 2020 : un peu en dessous, mais notre IC couvre environ ±0,08.
   - sMCI/pMCI : BA 0,53–0,67 pour le modèle CN/AD appliqué aux MCI, AUC 0,71 pour le modèle à 4 stades, contre 0,73–0,78 (Wen) et 0,74 (Nguyen 2021).
   - On est en dessous sur sMCI/pMCI : nous n'ajustons pas sur les MCI et n'avons qu'un examen par sujet.

9. **Vos explications sont-elles fidèles au modèle ?**
   - Contrôle avec un modèle aux poids aléatoires : sa carte IG corrèle à 0,75 (CN/AD) et 0,69 (4 stades) avec la vraie. Le détail au voxel est donc à prendre avec prudence ; le classement par zones est plus fiable.
   - Le grading par zone (ante hoc) s'accorde avec le consensus post hoc : Spearman 0,91 (CN/AD) et 0,60 (4 stades).
   - Test fort, zones sûres trouvées sur la validation : sans elles, on perd 0,041 d'AUC de validation en CN/AD (0,021 au hasard, 0,010 sans les zones des cartes) et 0,058 de kappa en 4 stades (0,033 au hasard, 0,029 sans les cartes). Les zones des cartes qui ne sont pas sûres ne coûtent presque rien. Au test, les écarts restent dans le bruit : le modèle réentraîné compense avec des zones voisines.

10. **À quoi sert le sélecteur ?**
    - Il garde 16 zones sur 113 en CN/AD et 24 en 4 stades, et les autres ont une influence exactement nulle : c'est une garantie par construction.
    - Mais il dépend peu du patient : son paramètre `a` reste entre 0,95 et 1,03.
    - Sans les scores des zones (sélecteur libre), il choisit mal : AUC de validation 0,836 contre 0,896, BA4 0,427 contre 0,455.

11. **Pourquoi le bout en bout et pas seulement deux temps ?**
    - En deux temps, le CNN est gelé après son entraînement seul ; il n'apprend pas ce qui sert au transformer.
    - Dans l'ablation, ajuster le CNN avec le reste, en partant de ses poids, gagne environ 0,01 en validation dans les deux tâches (AUC 0,908 contre 0,896, BA4 0,468 contre 0,455), plus que l'écart entre seeds (environ 0,005).
    - Le CNN seul reste nécessaire comme point de départ : de bout en bout depuis zéro, le modèle fait moins bien et devient instable (écart-type de 0,023 sur l'AUC).
    - C'est faisable parce que le sélecteur choisit les zones sans le CNN : seules les k zones gardées passent dans le CNN, ce qui tient dans le GPU.
