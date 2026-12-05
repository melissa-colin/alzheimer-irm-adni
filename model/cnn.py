"""Le CNN des zones : un CNN 3D partagé encode chaque zone en un vecteur de 128.

Entraînement pli par pli, sur le train du pli : chaque zone doit prédire seule la classe du
sujet (« grading » par patch, comme Coupé 2012 et Nguyen 2021). Le meilleur modèle est
choisi sur l'AUC de validation (probabilité moyenne des zones).
- tâche binaire : une probabilité par zone ;
- tâche ordinale : un score de gravité par zone moins 3 seuils ordonnés partagés ; l'AUC de
  validation est la moyenne des AUC CN/AD et sMCI/pMCI.
Sorties dans data/features/<cnn>/ : encodeur_pli<k>.pt et features_pli<k>.npz (format de
docs/interface_cnn_transformer.md).

Trois CNN au choix (--archi) :
- origine : le CNN de alzheimer-irm-adni ;
- resnet_bn : origine + blocs résiduels, IRM autour de la zone en 3e canal, pooling moyenne + max,
  zones droites en miroir ;
- resnet_gn : notre première version (GroupNorm, IRM autour de la zone à la place de l'IRM masquée).
"""
import json
import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

import config as C
from donnees import Zones, charger_zones, cible, sujets_pli

DIM = 128


def bloc(c_in, c_out, pool):
    couches = [nn.Conv3d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm3d(c_out), nn.LeakyReLU(0.1, True),
               nn.Conv3d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm3d(c_out), nn.LeakyReLU(0.1, True)]
    return nn.Sequential(*couches, *([nn.MaxPool3d(2)] if pool else []))


class EncodeurOrigine(nn.Module):
    """Encodeur partagé (cube 2×40³ -> vecteur DIM) et une tête par zone.

    BatchNorm plutôt qu'InstanceNorm : l'intensité moyenne d'une zone (plus de LCR) est un
    signe d'atrophie, l'InstanceNorm l'effacerait.
    """

    contexte = None

    def __init__(self, n_zones, canaux=(16, 32, 64, 128), dim=DIM, ordinal=False, **_):
        super().__init__()
        blocs = [bloc(c_in, c_out, pool=i < 3) for i, (c_in, c_out) in enumerate(zip((2,) + canaux[:-1], canaux))]
        self.features = nn.Sequential(*blocs, nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(canaux[-1], dim))
        self.tete = nn.Linear(dim, 1)
        self.biais_zone = nn.Parameter(torch.zeros(n_zones))
        if ordinal:  # seuils b1 < b2 < b3, partagés par les zones
            self.b1 = nn.Parameter(torch.tensor(-1.0))
            self.ecarts = nn.Parameter(torch.ones(2))

    def seuils(self):
        return torch.cat([self.b1[None], self.b1 + torch.cumsum(F.softplus(self.ecarts), 0)])

    def forward(self, x):
        """x : B×K×2×T³ -> (vecteurs B×K×DIM, logit ou gravité par zone B×K)."""
        B, K = x.shape[:2]
        h = self.features(x.flatten(0, 1)).view(B, K, -1)
        return h, self.tete(h).squeeze(-1) + self.biais_zone


def miroir_zones(noms):
    """True pour les zones droites, qu'on retourne pour qu'elles ressemblent aux zones gauches."""
    return torch.tensor([n.endswith("_D") for n in noms])


class BlocResBN(nn.Module):
    """Deux conv 3×3×3 avec un raccourci. Au départ le bloc laisse passer son entrée telle quelle."""

    def __init__(self, c_in, c_out):
        super().__init__()
        self.branche = nn.Sequential(nn.Conv3d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm3d(c_out),
                                     nn.LeakyReLU(0.1, True),
                                     nn.Conv3d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm3d(c_out))
        nn.init.zeros_(self.branche[-1].weight)
        self.raccourci = (nn.Identity() if c_in == c_out else
                          nn.Sequential(nn.Conv3d(c_in, c_out, 1, bias=False), nn.BatchNorm3d(c_out)))

    def forward(self, x):
        return F.leaky_relu(self.branche(x) + self.raccourci(x), 0.1, inplace=True)


class EncodeurResnetBN(nn.Module):
    """Le CNN d'origine avec des blocs résiduels, un 3e canal (l'IRM autour de la zone),
    un pooling moyenne + max et les zones droites en miroir.

    x : B×K×3×40³ -> (vecteurs B×K×DIM, logit ou gravité par zone B×K).
    """

    contexte = "canal"

    def __init__(self, n_zones, canaux=(16, 32, 64, 128), dim=DIM, ordinal=False, noms_zones=None, **_):
        super().__init__()
        self.register_buffer("miroir", miroir_zones(noms_zones or charger_zones()[0]), persistent=False)
        c1, c2, c3, c4 = canaux
        self.entree = bloc(3, c1, pool=True)
        self.etages = nn.Sequential(BlocResBN(c1, c2), nn.MaxPool3d(2), BlocResBN(c2, c3), nn.MaxPool3d(2),
                                    BlocResBN(c3, c4))
        self.projection = nn.Linear(2 * c4, dim)
        self.tete = nn.Linear(dim, 1)
        self.biais_zone = nn.Parameter(torch.zeros(n_zones))
        if ordinal:
            self.b1 = nn.Parameter(torch.tensor(-1.0))
            self.ecarts = nn.Parameter(torch.ones(2))

    def seuils(self):
        return torch.cat([self.b1[None], self.b1 + torch.cumsum(F.softplus(self.ecarts), 0)])

    def forward(self, x):
        B, K = x.shape[:2]
        x = torch.where(self.miroir[None, :, None, None, None, None], x.flip(3), x)
        h = self.etages(self.entree(x.flatten(0, 1)))
        h = torch.cat([F.adaptive_avg_pool3d(h, 1), F.adaptive_max_pool3d(h, 1)], 1).flatten(1)
        h = self.projection(h).view(B, K, -1)
        return h, self.tete(h).squeeze(-1) + self.biais_zone


def _gn(c):
    return nn.GroupNorm(min(8, c // 4), c)


class BlocResGN(nn.Module):
    """Deux conv 3×3×3 avec un raccourci, en GroupNorm."""

    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv1, self.n1 = nn.Conv3d(c_in, c_out, 3, padding=1, bias=False), _gn(c_out)
        self.conv2, self.n2 = nn.Conv3d(c_out, c_out, 3, padding=1, bias=False), _gn(c_out)
        self.raccourci = (nn.Identity() if c_in == c_out else
                          nn.Sequential(nn.Conv3d(c_in, c_out, 1, bias=False), _gn(c_out)))

    def forward(self, x):
        h = F.relu(self.n1(self.conv1(x)), inplace=True)
        h = self.n2(self.conv2(h))
        return F.relu(h + self.raccourci(x), inplace=True)


class CNNZoneGN(nn.Module):
    """Un cube 2×40³ -> un vecteur de taille dim."""

    def __init__(self, dim=DIM, canaux=(16, 32, 64, 128), dropout=0.2):
        super().__init__()
        c1, c2, c3, c4 = canaux
        self.entree = nn.Sequential(nn.Conv3d(2, c1, 3, padding=1, bias=False), _gn(c1),
                                    nn.ReLU(inplace=True), nn.MaxPool3d(2))
        self.etages = nn.Sequential(BlocResGN(c1, c2), nn.MaxPool3d(2),
                                    BlocResGN(c2, c3), nn.MaxPool3d(2),
                                    BlocResGN(c3, c4))
        self.projection = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * c4, dim))

    def forward(self, x):
        h = self.etages(self.entree(x))
        h = torch.cat([F.adaptive_avg_pool3d(h, 1), F.adaptive_max_pool3d(h, 1)], 1).flatten(1)
        return self.projection(h)


class EncodeurResnetGN(nn.Module):
    """Notre première version : CNNZoneGN, puis un vecteur appris par zone et une LayerNorm.
    Le canal IRM garde l'image autour de la zone, les zones droites sont en miroir.

    x : B×K×2×40³ -> (vecteurs B×K×DIM, logit ou gravité par zone B×K).
    """

    contexte = "remplace"

    def __init__(self, n_zones, dim=DIM, ordinal=False, noms_zones=None, **kw):
        super().__init__()
        self.register_buffer("miroir", miroir_zones(noms_zones or charger_zones()[0]), persistent=False)
        self.cnn = CNNZoneGN(dim, **kw)
        self.embedding_zone = nn.Parameter(torch.zeros(n_zones, dim))
        nn.init.trunc_normal_(self.embedding_zone, std=0.02)
        self.norme = nn.LayerNorm(dim)
        self.tete = nn.Linear(dim, 1)
        self.biais_zone = nn.Parameter(torch.zeros(n_zones))
        if ordinal:
            self.b1 = nn.Parameter(torch.tensor(-1.0))
            self.ecarts = nn.Parameter(torch.ones(2))

    def seuils(self):
        return torch.cat([self.b1[None], self.b1 + torch.cumsum(F.softplus(self.ecarts), 0)])

    def forward(self, x):
        B, K = x.shape[:2]
        x = torch.where(self.miroir[None, :, None, None, None, None], x.flip(3), x)
        h = self.cnn(x.flatten(0, 1)).view(B, K, -1)
        h = self.norme(h + self.embedding_zone)
        return h, self.tete(h).squeeze(-1) + self.biais_zone


ARCHIS = {"origine": EncodeurOrigine, "resnet_bn": EncodeurResnetBN, "resnet_gn": EncodeurResnetGN}


def EncodeurZones(n_zones, archi="resnet_bn", **kw):
    return ARCHIS[archi](n_zones, **kw)


def archi_depuis_poids(etat):
    """Retrouve le CNN d'un fichier de poids d'après le nom de ses couches."""
    if "embedding_zone" in etat:
        return "resnet_gn"
    return "resnet_bn" if any(k.startswith("etages.") for k in etat) else "origine"


def charger_encodeur(cnn, pli, n_zones, device="cpu"):
    etat = torch.load(C.FEATURES / cnn / f"encodeur_pli{pli}.pt", map_location="cpu")
    enc = EncodeurZones(n_zones, archi_depuis_poids(etat), ordinal="b1" in etat)
    enc.load_state_dict(etat)
    return enc.to(device).eval()


@torch.no_grad()
def encoder_tous(modele, zones, indices, batch=8):
    modele.eval()
    feats, logits = [], []
    for i in range(0, len(indices), batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, lg = modele(zones.cubes(indices[i:i + batch]))
        feats.append(h.float().cpu())
        logits.append(lg.float().cpu())
    return torch.cat(feats).numpy(), torch.cat(logits).numpy()


def auc_validation(y, logits, seuils=None):
    """Binaire : AUC de la probabilité moyenne des zones. Ordinal : moyenne des AUC CN/AD et
    sMCI/pMCI de la gravité (somme des probabilités cumulées moyennes des zones)."""
    if seuils is None:
        return roc_auc_score(y, torch.sigmoid(torch.as_tensor(logits)).mean(1))
    gravite = torch.sigmoid(torch.as_tensor(logits)[..., None] - seuils).mean(1).sum(1).numpy()
    cnad, mci = np.isin(y, [0, 3]), np.isin(y, [1, 2])
    return (roc_auc_score(y[cnad] == 3, gravite[cnad]) + roc_auc_score(y[mci] == 2, gravite[mci])) / 2


def entrainer_pli(args, pli, sujets, zones, device):
    torch.manual_seed(args.graine + int(pli))
    np.random.seed(args.graine + int(pli))
    ordinal = args.tache == "ordinal"
    train, val, _ = sujets_pli(sujets, args.tache, pli)
    i_tr, i_va = train["index"].to_numpy(), val["index"].to_numpy()
    y_tr, y_va = cible(train, args.tache), cible(val, args.tache)
    y_par_index = torch.zeros(len(sujets), device=device)
    y_par_index[torch.as_tensor(i_tr, device=device)] = torch.as_tensor(y_tr, device=device).float()
    effectifs = np.bincount(y_tr)
    poids_classe = torch.tensor(len(y_tr) / (len(effectifs) * effectifs), device=device).float()
    print(f"[CNN {args.archi} {args.tache} pli {pli}] train {effectifs.tolist()} ({', '.join(C.CLASSES[args.tache])}), "
          f"val {len(y_va)}", flush=True)

    modele = EncodeurZones(len(zones), args.archi, ordinal=ordinal, noms_zones=zones.noms).to(device)
    opt = torch.optim.AdamW(modele.parameters(), lr=args.lr_cnn, weight_decay=1e-4)
    pas = args.epoques_cnn * math.ceil(len(i_tr) / args.batch_cnn)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr_cnn, total_steps=pas, pct_start=0.05)
    chemin = C.FEATURES / args.cnn / f"encodeur_pli{pli}.pt"
    meilleur, attente, journal = (-1.0, None), 0, []
    for ep in range(args.epoques_cnn):
        modele.train()
        pertes = []
        ordre = np.random.permutation(i_tr)
        for i in range(0, len(ordre), args.batch_cnn):
            b = ordre[i:i + args.batch_cnn]
            yb = y_par_index[torch.as_tensor(b, device=device)]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, lg = modele(zones.cubes(b, decalage=2))
            if ordinal:  # 3 entropies croisées « classe > j » par zone, pondérées par classe
                cumul = lg.float()[..., None] - modele.seuils()
                cibles = (yb[:, None] > torch.arange(3, device=device)).float()[:, None].expand_as(cumul)
                par_sujet = F.binary_cross_entropy_with_logits(cumul, cibles, reduction="none").sum(-1).mean(1)
                w = poids_classe[yb.long()]
                perte = (par_sujet * w).sum() / w.sum()
            else:
                perte = F.binary_cross_entropy_with_logits(lg.float(), yb[:, None].expand_as(lg),
                                                           pos_weight=poids_classe[1] / poids_classe[0])
            opt.zero_grad(set_to_none=True)
            perte.backward()
            nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
            opt.step()
            sched.step()
            pertes.append(perte.item())
        _, lg_va = encoder_tous(modele, zones, i_va)
        auc = auc_validation(y_va, lg_va, modele.seuils().detach().cpu() if ordinal else None)
        journal.append({"epoque": ep, "perte": np.mean(pertes), "val_auc": auc})
        print(f"[CNN {args.tache} pli {pli}] ep {ep:3d} perte {np.mean(pertes):.3f} val AUC {auc:.3f}", flush=True)
        if auc > meilleur[0]:
            meilleur, attente = (auc, ep), 0
            torch.save(modele.state_dict(), chemin)
        else:
            attente += 1
            if attente >= args.patience_cnn:
                break
    pd.DataFrame(journal).to_csv(C.FEATURES / args.cnn / f"journal_pli{pli}.csv", index=False)
    modele.load_state_dict(torch.load(chemin, map_location=device))
    return modele, meilleur


def entrainer(args):
    """Entraîne le CNN des zones sur chaque pli et exporte les vecteurs des 817 sujets."""
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = True
    (C.FEATURES / args.cnn).mkdir(parents=True, exist_ok=True)
    sujets = C.charger_sujets()
    zones = Zones(torch.from_numpy(np.load(C.PREPROCESSED / "volumes.npy")).to(device), device,
                  contexte=ARCHIS[args.archi].contexte)
    bilan = {}
    for pli in args.plis.split(","):
        modele, (auc, ep) = entrainer_pli(args, pli, sujets, zones, device)
        idx = sujets["index"].to_numpy()
        feats, _ = encoder_tous(modele, zones, idx)
        np.savez_compressed(C.FEATURES / args.cnn / f"features_pli{pli}.npz", features=feats.astype(np.float32),
                            index=idx, zones=np.array(zones.noms), presente=np.ones((len(idx), len(zones)), bool))
        bilan[pli] = {"archi": args.archi, "val_auc": auc, "meilleure_epoque": ep,
                      "parametres": sum(p.numel() for p in modele.parameters())}
        print(f"[CNN pli {pli}] gardé : époque {ep}, val AUC {auc:.3f} ; features exportées", flush=True)
        (C.FEATURES / args.cnn / f"bilan_{args.tache}.json").write_text(json.dumps(bilan, indent=1))
