"""Méthodes de l'état de l'art refaites sur notre découpage, pour les comparer à notre modèle.

    python etat_art.py --methode wen_svm --tache CN_AD          # SVM linéaire sur les voxels (Wen et al. 2020)
    python etat_art.py --methode wen_cnn3d --tache CN_AD        # CNN 3D sur le cerveau entier (Wen et al. 2020)
    python etat_art.py --methode wen_cnn3d --tache sMCI_pMCI    # ajusté depuis le modèle CN/AD du même fold
    python etat_art.py --methode wen_hippocampes --tache CN_AD  # CNN 3D sur les deux hippocampes (Wen et al. 2020)
    python etat_art.py --methode li_ordinal --tache ordinal     # classement ordinal, hippocampes (Li et al. 2017)
    python eval.py --nom etat_art/wen_cnn3d_cn_ad               # évaluation sur le test, comme nos runs

Écarts aux articles, faute de données ou de temps : nos IRM (alignées, recadrées, intensité
ramenée entre 0 et 1) au lieu de leur prétraitement ; le SVM lit l'intensité (sous-échantillonnée
par 2) au lieu des cartes de matière grise ; pas de pré-entraînement par autoencodeur (Wen) ; Li
et al. : boîtes centrées sur l'hippocampe de l'atlas, Adam et arrêt précoce au lieu de 120 000
itérations de SGD, translations de 2 voxels comme seule augmentation."""
import argparse
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
}


def entrees(methode, volumes, idx, decalage=0):
    """Lot d'entrées sur le GPU : cerveau entier, ou boîtes des hippocampes (gauche, droite)."""
    v = volumes[torch.as_tensor(idx)].to(C.DEVICE)   # IRM gardées en mémoire CPU, un lot à la fois sur le GPU
    if decalage:
        v = torch.roll(v, tuple(int(d) for d in np.random.randint(-decalage, decalage + 1, 3)), (1, 2, 3))
    v = v.float() / 255
    if methode == "wen_cnn3d":
        return v[:, None]
    taille = (50, 50, 50) if methode == "wen_hippocampes" else (29, 55, 21)
    return torch.stack([v[(slice(None),) + b] for b in boites(taille)], 1)


def logits(methode, modele, x):
    if methode == "wen_hippocampes":   # un même CNN pour les deux côtés
        return torch.stack([modele(x[:, k:k + 1]) for k in range(2)], 1)   # (B, 2 côtés, 2 classes)
    return modele(x)


def probas(methode, lg, poids_cotes=None):
    if methode == "li_ordinal":
        return torch.sigmoid(lg)   # P(stade > k), k = 1..3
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
    modele = Modele().to(C.DEVICE)
    with torch.no_grad():
        modele(entrees(methode, volumes, i_tr[:2])[:, :1] if methode == "wen_hippocampes"
               else entrees(methode, volumes, i_tr[:2]))   # dimensions des couches « lazy »
    if depart is not None:
        modele.load_state_dict(depart)
    opt = torch.optim.Adam(modele.parameters(), lr=lr, weight_decay=wd)
    poids = len(y_tr) / (y_tr.max().item() + 1) / torch.bincount(y_tr).float()

    def predire(df, poids_cotes=None, bruts=False):
        modele.eval()
        idx, out = df["index"].to_numpy(), []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(idx), batch):
                out.append(logits(methode, modele, entrees(methode, volumes, idx[i:i + batch])).float())
        lg = torch.cat(out)
        return lg if bruts else probas(methode, lg, poids_cotes).cpu().numpy()

    def perte_lot(lg, y):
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
            perte = perte_lot(lg, y_tr[b])
            opt.zero_grad()
            perte.backward()
            opt.step()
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
    a.add_argument("--methode", required=True, choices=["wen_svm", "wen_cnn3d", "wen_hippocampes", "li_ordinal"])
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
