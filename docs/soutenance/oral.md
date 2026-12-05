# Soutenance du 7 décembre (11h00, 15 min + questions)

Chiffres marqués [à vérifier] : ils changeront avec le réentraînement du 6 décembre.

Les notes de chaque slide sont dans `soutenance.tex`, en commentaires `% NOTE (durée, orateur)`.

## Répartition

| Orateur | Slides | Contenu | Durée | Fin à |
|---|---|---|---|---|
| Mélissa | 1 à 4 | titre, problème, données et protocole, prétraitement | 3:45 | 3:45 |
| Noé | 5 à 7 | modèle, CN contre AD, 4 stades | 4:00 | 7:45 |
| Aïche | 8 à 12 | comparaison des CNN (son CNN resnet_bn), ablation, 10 méthodes post hoc, zones sûres, explication ante hoc | 4:45 | 12:30 |
| Manal | 13 à 16 | test fort, commandes et rapport patient, limites, résumé | 2:30 | 15:00 |

La démo des commandes (slide 14) est réduite à 15 s pour laisser 45 s à l'ablation ; si on déborde, la couper et la montrer aux questions.

## Transitions

- **Mélissa → Noé** (après le prétraitement) : « On a donc 113 zones et un score par zone ; Noé va montrer comment le modèle s'en sert. »
- **Noé → Aïche** (après les 4 stades) : « Le CNN des zones est une brique qu'on peut changer ; Aïche a testé une autre architecture. »
- **Aïche → Manal** (après l'ante hoc) : « Deux familles de méthodes désignent les mêmes zones ; Manal va montrer comment on vérifie qu'elles comptent. »

## Questions probables du jury

1. **Comment évitez-vous la fuite de données ?**
   - Le découpage se fait par sujet, un examen par sujet, et il est commun à tout le groupe.
   - Tout ce qui utilise les labels est calculé sur le train de chaque pli : cartes de différence, scores des zones, normalisations.
   - Le test n'est lu qu'à l'évaluation finale.

2. **Pourquoi l'accuracy équilibrée et pas l'accuracy ?**
   - Les classes sont déséquilibrées : 46 CN contre 38 AD, et 26 sMCI dans le test à 4 classes.
   - La BA moyenne la sensibilité de chaque classe, et le hasard vaut toujours 0,5 en binaire et 0,25 à 4 classes.

3. **Pourquoi une tête ordinale ?**
   - Les stades sont ordonnés (CN < sMCI < pMCI < AD).
   - Un score de gravité et 3 seuils ordonnés (style CORAL) punissent moins une erreur d'un stade qu'une erreur de trois.
   - Résultat : kappa quadratique [à vérifier : 0,60] et [à vérifier : 87 %] des prédictions exactes ou à un stade près.

4. **Vos résultats sont-ils stables ?**
   - Sur 5 graines des têtes, l'écart-type est de [à vérifier : 0,004] en AUC de validation et de [à vérifier : 0,014] en BA de test.
   - CN/AD : BA de test [à vérifier : 0,844 ± 0,014].
   - La graine du premier run ([à vérifier : 0,865]) était favorable ; c'est pour ça qu'on donne la moyenne des graines.
   - La variance du CNN lui-même est en cours de mesure : \AFAIRE.

5. **Pourquoi choisir sur la validation alors que le test est meilleur ailleurs ?**
   - Avec 84 à 144 sujets de test, les IC font environ [à vérifier : ±0,08].
   - Choisir sur le test le rendrait optimiste.
   - Exemple : le sélecteur guidé par le grading gagne [à vérifier : 0,02] en validation mais perd au test. On a gardé les modèles déclarés avant cette expérience.

6. **L'attention, ce n'est pas une explication ?**
   - Non, à elle seule (Jain et Wallace 2019). C'est pour ça qu'on compare 10 méthodes post hoc.
   - Occlusion, Integrated Gradients et gradient × entrée s'accordent à [à vérifier : 0,93–0,99] (Spearman). L'attention brute s'en écarte pour le modèle ordinal.
   - On vérifie aussi par un test fort : réentraîner sans les zones.

7. **Les images sont seulement alignées sur une même grille : les zones sont-elles au bon endroit ?**
   - Non, pas exactement : l'atlas est le même pour tous et les ventricules grossissent.
   - On l'a mesuré : le noyau caudé ressort dans les cartes de différence parce qu'il borde les ventricules.
   - Le modèle, lui, s'appuie sur l'hippocampe et l'amygdale. Un alignement non linéaire, plus précis, est la première amélioration à faire.

8. **Comment vous situez-vous par rapport à la littérature ?** (en BA, chiffres vérifiés dans les articles)
   - CN/AD : [à vérifier : 0,844 ± 0,014], contre 0,86–0,88 pour les CNN 3D de Wen et al. 2020.
   - sMCI/pMCI : [à vérifier : 0,63–0,66] en transfert, contre 0,73–0,78 (Wen) et 0,74 (Nguyen 2021).
   - On est en dessous sur sMCI/pMCI : nous n'ajustons pas sur les MCI et n'avons qu'un examen par sujet.

9. **Vos explications sont-elles fidèles au modèle ?**
   - Contrôle avec un modèle aux poids aléatoires : sa carte corrèle à [à vérifier : 0,6] avec la vraie. Le détail au voxel est donc à prendre avec prudence ; le classement par zones est plus fiable.
   - Test fort : sans les zones sûres, l'AUC de validation perd [à vérifier : 0,037], contre [à vérifier : 0,007] en moyenne pour des zones au hasard.
   - Version avec les zones sûres trouvées sur la validation : \AFAIRE.

10. **À quoi sert le sélecteur ?**
    - Il garde 24 zones sur 113, et les autres ont une influence exactement nulle : c'est une garantie par construction.
    - Mais il dépend peu du patient : son paramètre `a` reste entre [à vérifier : 0,92 et 0,99].
    - Variante sans a priori (sélecteur libre) : \AFAIRE.
