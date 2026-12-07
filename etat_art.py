"""Méthodes de l'état de l'art refaites sur notre découpage, pour les comparer à notre modèle.

    python etat_art.py --methode wen_svm --tache CN_AD          # SVM linéaire sur les voxels (Wen et al. 2020)
    python etat_art.py --methode wen_cnn3d --tache CN_AD        # CNN 3D sur le cerveau entier (Wen et al. 2020)
    python etat_art.py --methode wen_cnn3d --tache sMCI_pMCI    # ajusté depuis le modèle CN/AD du même fold
    python etat_art.py --methode wen_hippocampes --tache CN_AD  # CNN 3D sur les deux hippocampes (Wen et al. 2020)
    python etat_art.py --methode li_ordinal --tache ordinal     # classement ordinal, hippocampes (Li et al. 2017)
    python etat_art.py --methode hope --tache ordinal           # ResNet 3D + perte ordinale (Wang et al. 2024)
    python etat_art.py --methode axial --tache CN_AD            # coupes axiales, VGG16 + attention (Lozupone et al. 2026)
    python etat_art.py --methode axial --tache sMCI_pMCI        # ajusté depuis le modèle CN/AD du même fold
    python etat_art.py --methode korolev_voxcnn --tache CN_AD   # CNN 3D plat (Korolev et al. 2017)
    python etat_art.py --methode korolev_voxresnet --tache CN_AD  # CNN 3D résiduel (Korolev et al. 2017)
    python etat_art.py --methode medicalnet --tache CN_AD       # ResNet-18 3D pré-entraîné MedicalNet (Chen et al. 2019)
    python etat_art.py --methode densenet3d --tache CN_AD       # DenseNet-121 3D (Huang et al. 2017 ; Dufumier et al.)
    python eval.py --nom etat_art/wen_cnn3d_cn_ad               # évaluation sur le test, comme nos runs

Écarts aux articles, faute de données ou de temps : nos IRM (alignées, recadrées, intensité
ramenée entre 0 et 1) au lieu de leur prétraitement ; le SVM lit l'intensité (sous-échantillonnée
par 2) au lieu des cartes de matière grise ; pas de pré-entraînement par autoencodeur (Wen) ; Li
et al. : boîtes centrées sur l'hippocampe de l'atlas, Adam et arrêt précoce au lieu de 120 000
itérations de SGD, translations de 2 voxels comme seule augmentation. HOPE : entraîné directement sur
les 4 stades (l'article fusionne sMCI et pMCI), séparation des prototypes simplifiée. AXIAL : une
coupe sur deux parmi les 80 axiales centrales, à leur taille (160 x 200) au lieu de 224 x 224."""
import argparse
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.svm import LinearSVC

import config as C
from donnees import charger_zones, cible, sujets_pli
from model.entrainement import score_validation


def parties(sujets, tache, pli):
    train, val, test = sujets_pli(sujets, tache, pli)
    p = {"val": (val, tache), "test": (test, tache)}
    if tache == "CN_AD":   # appliqué aux MCI du test (pMCI = positif), comme nos modèles
        p["mci_test"] = (sujets[sujets["groupe"].isin(["sMCI", "pMCI"]) & (sujets["split"] == "test")], "sMCI_pMCI")
    return train, p


def sortie(p, predire):
    return {nom: {"index": df["index"].tolist(), "y": cible(df, t).tolist(), "p_avec": predire(df).tolist()}
            for nom, (df, t) in p.items()}


# ---------------------------------------------------------------- SVM linéaire (Wen et al., §4.3.5)
def wen_svm(sujets, tache, pli, volumes):
    train, p = parties(sujets, tache, pli)
    X = lambda df: volumes[df["index"].to_numpy()]  # noqa: E731
    y_tr, val = cible(train, tache), p["val"][0]
    meilleur = None
    for c in [1e-5, 1e-4, 1e-3, 1e-2]:   # C choisi sur la validation du fold
        m = LinearSVC(C=c, class_weight="balanced", max_iter=20000).fit(X(train), y_tr)
        s = score_validation(cible(val, tache), m.decision_function(X(val)))
        if meilleur is None or s > meilleur[0]:
            meilleur = (s, m)
    m = meilleur[1]
    return sortie(p, lambda df: 1 / (1 + np.exp(-m.decision_function(X(df)))))


def volumes_svm():
    v = np.load(C.PREPROCESSED / "volumes.npy", mmap_mode="r")
    out = []
    for i in range(0, len(v), 32):
        x = torch.as_tensor(np.asarray(v[i:i + 32])).float()[:, None] / 255
        out.append(F.avg_pool3d(x, 2).flatten(1).numpy())
    out = np.concatenate(out)
    garde = out.std(0) > 0
    return (out[:, garde] - out[:, garde].mean(0)) / out[:, garde].std(0)


# ---------------------------------------------------------------- réseaux
class Wen3D(nn.Module):
    """CNN 3D sur le cerveau entier : 5 blocs (8 à 128 canaux), dropout 0,5, FC 1300 -> 50 -> 2 (eTable 1)."""

    def __init__(self):
        super().__init__()
        couches, c = [], 1
        for s in [8, 16, 32, 64, 128]:
            couches += [nn.Conv3d(c, s, 3, padding=1), nn.BatchNorm3d(s), nn.ReLU(), nn.MaxPool3d(2, ceil_mode=True)]
            c = s
        self.conv = nn.Sequential(*couches)
        self.fc = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.LazyLinear(1300), nn.ReLU(),
                                nn.Linear(1300, 50), nn.ReLU(), nn.Linear(50, 2))

    def forward(self, x):
        return self.fc(self.conv(x))


class WenROI(nn.Module):
    """CNN 3D sur un cube de 50 mm autour d'un hippocampe : 4 blocs (15, 25, 50, 50), FC 50 -> 40 -> 2 (eTable 2)."""

    def __init__(self):
        super().__init__()
        couches, c = [], 1
        for s in [15, 25, 50, 50]:
            couches += [nn.Conv3d(c, s, 3), nn.BatchNorm3d(s), nn.ReLU(), nn.MaxPool3d(2)]
            c = s
        self.conv = nn.Sequential(*couches)
        self.fc = nn.Sequential(nn.Flatten(), nn.LazyLinear(50), nn.ReLU(), nn.Linear(50, 40), nn.ReLU(),
                                nn.Linear(40, 2))

    def forward(self, x):
        return self.fc(self.conv(x))


class BlocRes(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.a = nn.Sequential(nn.Conv3d(c_in, c_out, 3, padding=1), nn.BatchNorm3d(c_out), nn.ReLU(),
                               nn.Conv3d(c_out, c_out, 3, padding=1), nn.BatchNorm3d(c_out))
        self.r = nn.Conv3d(c_in, c_out, 1)

    def forward(self, x):
        return F.max_pool3d(F.relu(self.a(x) + self.r(x)), 2, ceil_mode=True)


class LiOrdinal(nn.Module):
    """Deux branches (une par hippocampe) : conv 64 puis 3 blocs résiduels (64, 128, 128), FC 256 ;
    concaténation, dropout 0,5, 3 sorties « stade > k » (Li et al. 2017)."""

    def __init__(self):
        super().__init__()
        branche = lambda: nn.Sequential(nn.Conv3d(1, 64, 3, padding=1), nn.BatchNorm3d(64), nn.ReLU(),  # noqa: E731
                                        BlocRes(64, 64), BlocRes(64, 128), BlocRes(128, 128),
                                        nn.Flatten(), nn.LazyLinear(256), nn.ReLU())
        self.g, self.d = branche(), branche()
        self.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(512, 3))

    def forward(self, x):
        return self.fc(torch.cat([self.g(x[:, 0:1]), self.d(x[:, 1:2])], 1))


class Bloc18(nn.Module):
    def __init__(self, c_in, c_out, pas):
        super().__init__()
        self.a = nn.Sequential(nn.Conv3d(c_in, c_out, 3, pas, 1, bias=False), nn.BatchNorm3d(c_out), nn.ReLU(),
                               nn.Conv3d(c_out, c_out, 3, 1, 1, bias=False), nn.BatchNorm3d(c_out))
        self.r = nn.Identity() if pas == 1 and c_in == c_out else nn.Sequential(
            nn.Conv3d(c_in, c_out, 1, pas, bias=False), nn.BatchNorm3d(c_out))

    def forward(self, x):
        return F.relu(self.a(x) + self.r(x))


class Hope(nn.Module):
    """ResNet-18 3D sur l'IRM en 128^3 (Wang et al. 2024). Garde le vecteur avant la couche finale
    (self.z) et les prototypes des classes pour la perte « hybrid-granularity »."""

    def __init__(self, n_classes):
        super().__init__()
        couches, c = [nn.Conv3d(1, 64, 7, 2, 3, bias=False), nn.BatchNorm3d(64), nn.ReLU(), nn.MaxPool3d(3, 2, 1)], 64
        for s, pas in [(64, 1), (128, 2), (256, 2), (512, 2)]:
            couches += [Bloc18(c, s, pas), Bloc18(s, s, 1)]
            c = s
        self.conv = nn.Sequential(*couches, nn.AdaptiveAvgPool3d(1), nn.Flatten())
        self.fc = nn.Linear(512, n_classes)
        self.register_buffer("proto", torch.zeros(n_classes, 512))
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        self.z = self.conv(x)
        return self.fc(self.z)


class Rang(torch.autograd.Function):
    """Rang différentiable par « blackbox » (Vlastelica et al.), comme RankSim."""

    @staticmethod
    def forward(ctx, x, lam):
        r = (x.argsort(-1).argsort(-1).float() + 1) / x.shape[-1]
        ctx.lam = lam
        ctx.save_for_backward(x, r)
        return r

    @staticmethod
    def backward(ctx, g):
        x, r = ctx.saved_tensors
        r2 = (x + ctx.lam * g).argsort(-1).argsort(-1).float() / x.shape[-1] + 1 / x.shape[-1]
        return -(r - r2) / (ctx.lam + 1e-8), None


def perte_hope(modele, y):
    """Classement des similarités (RankSim, poids 20), compacité vers le prototype de la classe
    (moyenne glissante, m = 0,9) et éloignement des autres prototypes."""
    z = F.normalize(modele.z.float(), dim=1)
    with torch.no_grad():
        for c in y.unique():
            m = F.normalize(z[y == c].mean(0), dim=0)
            modele.proto[c] = m if modele.proto[c].abs().sum() == 0 else F.normalize(0.9 * modele.proto[c] + 0.1 * m, dim=0)
    sim = z @ z.T
    cible_rang = Rang.apply(-(y[:, None] - y[None]).abs().float() + 1e-3 * torch.rand_like(sim), 2.0).detach()
    rank = F.mse_loss(Rang.apply(sim, 2.0), cible_rang)
    cos = z @ modele.proto.T
    vraie = F.one_hot(y, cos.shape[1]).bool()
    compact = (1 - cos[vraie]).mean()
    separe = cos[~vraie].clamp(min=0).mean()
    return 20 * rank + compact + separe


class Axial(nn.Module):
    """VGG16 ImageNet sur chaque coupe axiale (1er filtre sommé sur les canaux), vecteur de 512 par
    coupe, attention sur les coupes, couche finale (Lozupone et al. 2026)."""

    def __init__(self):
        super().__init__()
        vgg = torchvision.models.vgg16(weights="IMAGENET1K_V1").features
        c0 = nn.Conv2d(1, 64, 3, padding=1)
        c0.weight.data, c0.bias.data = vgg[0].weight.data.sum(1, keepdim=True), vgg[0].bias.data
        self.f = nn.Sequential(c0, *list(vgg)[1:])
        self.att, self.fc = nn.Linear(512, 1), nn.Linear(512, 2)
        self.geler(0.5)

    def geler(self, part):
        convs = [m for m in self.f if isinstance(m, nn.Conv2d)]
        self.n_gele = list(self.f).index(convs[int(round(part * len(convs))) - 1]) + 2   # jusqu'au ReLU inclus
        for k, m in enumerate(self.f):
            for q in m.parameters():
                q.requires_grad = k >= self.n_gele

    def forward(self, x):
        b, s = x.shape[:2]
        x = (x.reshape(b * s, 1, *x.shape[2:]) - 0.449) / 0.226
        with torch.no_grad():
            x = self.f[:self.n_gele](x)
        f = F.adaptive_avg_pool2d(self.f[self.n_gele:](x), 1).reshape(b, s, 512)
        a = torch.softmax(self.att(f), 1)
        return self.fc((a * f).sum(1))


class VoxCNN(nn.Module):
    """Korolev et al. 2017, figure 1a : 4 blocs de conv 3^3 (8, 16, 32, 64), FC 128, BatchNorm, dropout 0,7, FC 64, FC 2."""

    def __init__(self):
        super().__init__()
        couches, c = [], 1
        for s, n in [(8, 2), (16, 2), (32, 3), (64, 3)]:
            for _ in range(n):
                couches += [nn.Conv3d(c, s, 3, padding=1), nn.ReLU()]
                c = s
            couches.append(nn.MaxPool3d(2))
        self.conv = nn.Sequential(*couches)
        self.fc = nn.Sequential(nn.Flatten(), nn.LazyLinear(128), nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.7),
                                nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, x):
        return self.fc(self.conv(x))


class VoxRes(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a = nn.Sequential(nn.BatchNorm3d(c), nn.ReLU(), nn.Conv3d(c, c, 3, padding=1),
                               nn.BatchNorm3d(c), nn.ReLU(), nn.Conv3d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.a(x)


class VoxResNet(nn.Module):
    """Korolev et al. 2017, figure 1b : 6 blocs VoxRes (64, 64, 128), conv de pas 2 entre eux, max pool 7^3, FC 128, FC 2."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(1, 32, 3, padding=1), nn.BatchNorm3d(32), nn.ReLU(),
            nn.Conv3d(32, 32, 3, padding=1), nn.BatchNorm3d(32), nn.ReLU(),
            nn.Conv3d(32, 64, 3, stride=2, padding=1), VoxRes(64), VoxRes(64),
            nn.BatchNorm3d(64), nn.ReLU(), nn.Conv3d(64, 64, 3, stride=2, padding=1), VoxRes(64), VoxRes(64),
            nn.BatchNorm3d(64), nn.ReLU(), nn.Conv3d(64, 128, 3, stride=2, padding=1), VoxRes(128), VoxRes(128),
            nn.MaxPool3d(7))
        self.fc = nn.Sequential(nn.Flatten(), nn.LazyLinear(128), nn.ReLU(), nn.Linear(128, 2))

    def forward(self, x):
        return self.fc(self.conv(x))


class BlocMed(nn.Module):
    """Bloc de base de MedicalNet (raccourci de type A : moyenne puis zéros pour les canaux en plus)."""

    def __init__(self, c_in, c_out, pas=1, dil=1):
        super().__init__()
        self.conv1 = nn.Conv3d(c_in, c_out, 3, pas, dil, dil, bias=False); self.bn1 = nn.BatchNorm3d(c_out)
        self.conv2 = nn.Conv3d(c_out, c_out, 3, 1, dil, dil, bias=False); self.bn2 = nn.BatchNorm3d(c_out)
        self.pas, self.c_out = pas, c_out

    def forward(self, x):
        h = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        r = F.avg_pool3d(x, 1, self.pas) if self.pas > 1 else x
        if r.shape[1] < self.c_out:
            r = torch.cat([r, torch.zeros(r.shape[0], self.c_out - r.shape[1], *r.shape[2:], device=r.device, dtype=r.dtype)], 1)
        return F.relu(h + r)


class MedicalNet(nn.Module):
    """ResNet-18 3D de MedicalNet (Chen et al. 2019), poids pré-entraînés sur 23 jeux d'images médicales ;
    moyenne globale puis une couche de classification."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv3d(1, 64, 7, 2, 3, bias=False); self.bn1 = nn.BatchNorm3d(64)
        self.layer1 = nn.Sequential(BlocMed(64, 64), BlocMed(64, 64))
        self.layer2 = nn.Sequential(BlocMed(64, 128, 2), BlocMed(128, 128))
        self.layer3 = nn.Sequential(BlocMed(128, 256, 1, 2), BlocMed(256, 256, 1, 2))
        self.layer4 = nn.Sequential(BlocMed(256, 512, 1, 4), BlocMed(512, 512, 1, 4))
        self.fc = nn.Linear(512, 2)
        from huggingface_hub import hf_hub_download
        e = torch.load(hf_hub_download("TencentMedicalNet/MedicalNet-Resnet18", "resnet_18_23dataset.pth"),
                       map_location="cpu")["state_dict"]
        manque = self.load_state_dict({k.removeprefix("module."): v for k, v in e.items()}, strict=False)
        assert set(manque.missing_keys) == {"fc.weight", "fc.bias"}, manque

    def forward(self, x):
        x = F.max_pool3d(F.relu(self.bn1(self.conv1(x))), 3, 2, 1)
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(x.mean((2, 3, 4)))


class DenseNet3D(nn.Module):
    """DenseNet-121 3D (Huang et al. 2017), le meilleur CNN 3D du banc d'essai de Dufumier et al."""

    def __init__(self):
        super().__init__()
        from monai.networks.nets import DenseNet121
        self.net = DenseNet121(spatial_dims=3, in_channels=1, out_channels=2)

    def forward(self, x):
        return self.net(x)


def boites(taille):
    """Boîtes centrées sur les hippocampes gauche et droit de l'atlas."""
    noms, zones = charger_zones()
    out = []
    for cote in ["hippocampus_G", "hippocampus_D"]:
        debut, w = zones[noms.index(cote)]
        centre = np.array(debut) + np.array(w.shape) // 2
        lo = centre - np.array(taille) // 2
        out.append(tuple(slice(a, a + t) for a, t in zip(lo, taille)))
    return out


REGLAGES = {   # (modèle, lr, batch, époques, patience, weight decay) d'après les articles
    "wen_cnn3d": (Wen3D, 1e-4, 12, 50, 10, 0.0),
    "wen_hippocampes": (WenROI, 1e-5, 32, 200, 10, 1e-4),
    "li_ordinal": (LiOrdinal, 1e-4, 32, 100, 15, 0.0),
    "hope": (Hope, 2e-4, 8, 60, 15, 0.0),
    "axial": (Axial, 1e-4, 8, 40, 15, 1e-2),
    "korolev_voxcnn": (VoxCNN, 2.7e-5, 5, 150, 20, 0.0),
    "korolev_voxresnet": (VoxResNet, 1e-4, 3, 70, 15, 0.0),
    "medicalnet": (MedicalNet, 1e-4, 8, 50, 10, 0.0),
    "densenet3d": (DenseNet3D, 1e-4, 16, 50, 10, 0.0),   # batch 8 : BatchNorm instable, probabilités effondrées sur 2 folds
}


def entrees(methode, volumes, idx, decalage=0):
    """Lot d'entrées sur le GPU : cerveau entier, ou boîtes des hippocampes (gauche, droite)."""
    v = volumes[torch.as_tensor(idx)].to(C.DEVICE)   # IRM gardées en mémoire CPU, un lot à la fois sur le GPU
    if decalage:
        v = torch.roll(v, tuple(int(d) for d in np.random.randint(-decalage, decalage + 1, 3)), (1, 2, 3))
    v = v.float() / 255
    if methode == "wen_cnn3d":
        return v[:, None]
    if methode == "hope":
        return F.interpolate(v[:, None], size=(128, 128, 128), mode="trilinear", align_corners=False)
    if methode.startswith("korolev"):   # IRM ramenée à 110^3 comme dans l'article
        return F.interpolate(v[:, None], size=(110, 110, 110), mode="trilinear", align_corners=False)
    if methode in ("medicalnet", "densenet3d"):   # 128^3, intensité centrée-réduite sur le cerveau (comme MedicalNet)
        x = F.interpolate(v[:, None], size=(128, 128, 128), mode="trilinear", align_corners=False)
        m = x > 0
        moy = (x * m).sum((1, 2, 3, 4), keepdim=True) / m.sum((1, 2, 3, 4), keepdim=True)
        et = (((x - moy) * m) ** 2).sum((1, 2, 3, 4), keepdim=True) / m.sum((1, 2, 3, 4), keepdim=True)
        return (x - moy) / et.sqrt() * m
    if methode == "axial":   # 40 coupes axiales (une sur deux parmi les 80 centrales), (B, 40, 160, 200)
        m = v.shape[3] // 2
        x = v[..., m - 40:m + 40:2].permute(0, 3, 1, 2)
        if decalage and np.random.rand() < 0.3:
            x = x.flip(2)
        return x
    taille = (50, 50, 50) if methode == "wen_hippocampes" else (29, 55, 21)
    return torch.stack([v[(slice(None),) + b] for b in boites(taille)], 1)


def logits(methode, modele, x):
    if methode == "wen_hippocampes":   # un même CNN pour les deux côtés
        return torch.stack([modele(x[:, k:k + 1]) for k in range(2)], 1)   # (B, 2 côtés, 2 classes)
    return modele(x)


def probas(methode, lg, poids_cotes=None):
    if methode == "li_ordinal":
        return torch.sigmoid(lg)   # P(stade > k), k = 1..3
    if lg.shape[-1] == 4:   # 4 stades en softmax -> P(stade > k)
        return 1 - F.softmax(lg.float(), -1).cumsum(-1)[:, :3]
    p = F.softmax(lg.float(), -1)[..., 1]
    if methode == "wen_hippocampes":   # vote pondéré par la précision de validation de chaque côté
        w = torch.as_tensor(poids_cotes if poids_cotes is not None else [0.5, 0.5], device=p.device)
        p = (p * w).sum(1) / w.sum()
    return p


def reseau(methode, sujets, tache, pli, volumes, depart=None):
    torch.manual_seed(42 + int(pli))
    np.random.seed(42 + int(pli))
    Modele, lr, batch, epoques, patience, wd = REGLAGES[methode]
    if depart is not None:   # sMCI/pMCI : on repart du modèle CN/AD du fold (Wen et al., §4.5)
        lr, patience = 1e-5, 20
        wd = 1e-3 if methode == "wen_hippocampes" else wd
    train, p = parties(sujets, tache, pli)
    val = p["val"][0]
    i_tr = train["index"].to_numpy()
    y_tr = torch.as_tensor(cible(train, tache), device=C.DEVICE)
    modele = (Modele(4 if tache == "ordinal" else 2) if methode == "hope" else Modele()).to(C.DEVICE)
    with torch.no_grad():
        modele(entrees(methode, volumes, i_tr[:2])[:, :1] if methode == "wen_hippocampes"
               else entrees(methode, volumes, i_tr[:2]))   # dimensions des couches « lazy »
    if depart is not None:
        modele.load_state_dict(depart)
        if methode == "axial":   # transfert vers sMCI/pMCI : 75 % des couches gelées
            modele.geler(0.75)
    params = [q for q in modele.parameters() if q.requires_grad]
    if methode == "hope":
        opt = torch.optim.Adam(params, lr=lr, betas=(0.5, 0.999))
    elif methode == "axial":
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    elif methode == "korolev_voxresnet":   # SGD de Nesterov comme dans l'article
        opt = torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True)
    else:
        opt = torch.optim.Adam(params, lr=lr, weight_decay=wd)
    planning = torch.optim.lr_scheduler.ExponentialLR(opt, 0.95) if methode == "hope" else None
    poids = len(y_tr) / (y_tr.max().item() + 1) / torch.bincount(y_tr).float()

    def predire(df, poids_cotes=None, bruts=False):
        modele.eval()
        idx, out = df["index"].to_numpy(), []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(idx), batch):
                out.append(logits(methode, modele, entrees(methode, volumes, idx[i:i + batch])).float())
        lg = torch.cat(out)
        return lg if bruts else probas(methode, lg, poids_cotes).cpu().numpy()

    def perte_lot(lg, y, complete=False):
        if methode == "hope":
            return F.cross_entropy(lg.float(), y) + (perte_hope(modele, y) if complete else 0)
        if methode == "li_ordinal":   # 3 sous-problèmes binaires « stade > k »
            cibles = (y[:, None] > torch.arange(3, device=y.device)).float()
            return F.binary_cross_entropy_with_logits(lg.float(), cibles)
        if methode == "wen_hippocampes":
            return sum(F.cross_entropy(lg[:, k].float(), y) for k in range(2)) / 2
        return F.cross_entropy(lg.float(), y)

    def poids_cotes():
        if methode != "wen_hippocampes":
            return None
        lg, y = predire(val, bruts=True), cible(val, tache)
        acc = [((lg[:, k].argmax(-1).cpu().numpy() == y).mean()) for k in range(2)]
        return [a / sum(acc) for a in acc]

    meilleur, attente, meilleure_perte, etat = -1, 0, float("inf"), None
    for ep in range(epoques):
        modele.train()
        for b in np.array_split(np.random.permutation(len(i_tr)), int(np.ceil(len(i_tr) / batch))):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = logits(methode, modele, entrees(methode, volumes, i_tr[b], decalage=2))
            perte = perte_lot(lg, y_tr[b], complete=True)
            opt.zero_grad()
            perte.backward()
            opt.step()
        if planning is not None:
            planning.step()
        lg_va = predire(val, bruts=True)
        y_va = torch.as_tensor(cible(val, tache), device=C.DEVICE)
        with torch.no_grad():
            perte_va = perte_lot(lg_va, y_va).item()
        note = score_validation(cible(val, tache), probas(methode, lg_va, poids_cotes()).cpu().numpy())
        print(f"[{methode} {tache} fold {pli}] ep {ep:3d} val {note:.3f} perte {perte_va:.3f}", flush=True)
        if note > meilleur:   # modèle gardé : meilleure validation (BA ou AUC)
            meilleur, etat = note, {k: v.clone() for k, v in modele.state_dict().items()}
        if perte_va < meilleure_perte - 1e-4:
            meilleure_perte, attente = perte_va, 0
        else:
            attente += 1
            if attente >= patience:
                break
    modele.load_state_dict(etat)
    w = poids_cotes()
    return sortie(p, lambda df: predire(df, w)), etat


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--methode", required=True, choices=["wen_svm", "wen_cnn3d", "wen_hippocampes", "li_ordinal", "hope", "axial",
                                                        "korolev_voxcnn", "korolev_voxresnet", "medicalnet", "densenet3d"])
    a.add_argument("--tache", default="CN_AD", choices=["CN_AD", "sMCI_pMCI", "ordinal"])
    args = a.parse_args()
    nom = f"etat_art/{args.methode}_{args.tache.lower()}"
    dossier = C.RUNS / nom
    dossier.mkdir(parents=True, exist_ok=True)
    (dossier / "config.json").write_text(json.dumps({"nom": nom, "tache": args.tache, "methode": args.methode}))
    sujets = C.charger_sujets()
    if args.methode == "wen_svm":
        volumes = volumes_svm()
    else:
        volumes = torch.from_numpy(np.load(C.PREPROCESSED / "volumes.npy"))
    for pli in C.PLIS_CV:
        if args.methode == "wen_svm":
            res = wen_svm(sujets, args.tache, pli, volumes)
        else:
            depart = None
            if args.tache == "sMCI_pMCI":
                depart = torch.load(C.RUNS / f"etat_art/{args.methode}_cn_ad" / f"modele_pli{pli}.pt")
            res, etat = reseau(args.methode, sujets, args.tache, pli, volumes, depart)
            torch.save(etat, dossier / f"modele_pli{pli}.pt")
        (dossier / f"predictions_pli{pli}.json").write_text(json.dumps(res))
    print(f"fini ; évaluer : python eval.py --nom {nom}")
