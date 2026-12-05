# Comparaison des modèles CN/AD

Modèles testés (même découpage, 5 plis, même transformer). Seul le CNN des zones change :

| Modèle | Normalisation | Entrée | Couches | Pooling | Zones droites | Paramètres |
|---|---|---|---|---|---|---|
| `origin` | BatchNorm | 2 canaux (IRM dans la zone, masque) | 4 étages de 2 conv 3³ | moyenne | telles quelles | 896 k |
| `resnet_bn` | BatchNorm | 3 canaux (+ IRM autour de la zone) | 1er étage conv + 3 blocs résiduels | moyenne + max | miroir | 924 k |
| `resnet_gn` | GroupNorm | 2 canaux (IRM dans la zone, masque) | 1er étage conv + blocs résiduels, embedding de zone | – | – | 932 k |

Chaque zone -> cube 40³ -> vecteur de 128. `resnet_gn` = CNN déjà présent dans `data/`, non réentraîné.

Tête « avec » = avec âge/sexe. Seuil 0,5. Test = moyenne des 5 plis.

## Validation (moyenne des 5 plis)

| Modèle | Tête | AUC | BA | Accuracy | Sensibilité | Spécificité |
|---|---|---|---|---|---|---|
| `resnet_bn` | sans | 0.898 | 0.820 | 0.824 | 0.783 | 0.857 |
| `resnet_bn` | avec | 0.911 | 0.820 | 0.824 | 0.783 | 0.857 |
| `origin` | sans | 0.877 | 0.796 | 0.806 | 0.686 | 0.906 |
| `origin` | avec | 0.895 | 0.803 | 0.812 | 0.699 | 0.906 |
| `resnet_gn` | sans | 0.812 | 0.668 | 0.672 | 0.622 | 0.714 |
| `resnet_gn` | avec | 0.776 | 0.665 | 0.669 | 0.622 | 0.709 |

## Test CN vs AD (84 sujets : 46 CN, 38 AD)

| Modèle | Tête | AUC | BA | Accuracy | Sensibilité | Spécificité |
|---|---|---|---|---|---|---|
| `resnet_bn` | sans | 0.890 | 0.836 | 0.833 | 0.868 | 0.804 |
| `resnet_bn` | avec | 0.895 | 0.836 | 0.833 | 0.868 | 0.804 |
| `origin` | sans | 0.888 | 0.821 | 0.821 | 0.816 | 0.826 |
| `origin` | avec | 0.896 | 0.832 | 0.833 | 0.816 | 0.848 |
| `resnet_gn` | sans | 0.855 | 0.784 | 0.774 | 0.895 | 0.674 |
| `resnet_gn` | avec | 0.857 | 0.784 | 0.774 | 0.895 | 0.674 |

## Test sMCI vs pMCI (60 sujets : 26 sMCI, 34 pMCI)

| Modèle | Tête | AUC | BA | Accuracy | Sensibilité | Spécificité |
|---|---|---|---|---|---|---|
| `resnet_bn` | sans | 0.695 | 0.661 | 0.667 | 0.706 | 0.615 |
| `resnet_bn` | avec | 0.696 | 0.661 | 0.667 | 0.706 | 0.615 |
| `origin` | sans | 0.655 | 0.586 | 0.567 | 0.441 | 0.731 |
| `origin` | avec | 0.666 | 0.605 | 0.583 | 0.441 | 0.769 |
| `resnet_gn` | sans | 0.656 | 0.607 | 0.617 | 0.676 | 0.538 |
| `resnet_gn` | avec | 0.655 | 0.607 | 0.617 | 0.676 | 0.538 |

## AUC des CNN seuls (validation, par pli)

| CNN | pli 0 | pli 1 | pli 2 | pli 3 | pli 4 | moyenne |
|---|---|---|---|---|---|---|
| `resnet_bn` | 0.856 | 0.803 | 0.827 | 0.900 | 0.826 | 0.842 |
| `origin` | 0.876 | 0.823 | 0.823 | 0.910 | 0.800 | 0.847 |
| `resnet_gn` | 0.814 | 0.794 | 0.829 | 0.707 | 0.789 | 0.787 |
