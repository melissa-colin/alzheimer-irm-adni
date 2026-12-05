"""CNN 3D partagé qui encode chaque zone en un vecteur de 128, entraîné pli par pli à prédire
la classe du sujet depuis chaque zone seule (« grading »). Sorties dans data/features/<cnn>/.
BatchNorm et pas InstanceNorm : l'intensité moyenne d'une zone dit s'il y a perte de tissu."""
import json
import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C
from donnees import Zones, charger_zones, cible, sujets_pli
from model.evaluation import auc
from model.tetes import Seuils

EPOQUES, PATIENCE, BATCH, LR = 60, 15, 4, 3e-4


def bloc(c_in, c_out):
    return nn.Sequential(nn.Conv3d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm3d(c_out),
                         nn.LeakyReLU(0.1, True),
                         nn.Conv3d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm3d(c_out),
                         nn.LeakyReLU(0.1, True))


class Encodeur(nn.Module):

    def __init__(self, ordinal):
        super().__init__()
        self.tete = nn.Linear(128, 1)
        self.biais_zone = nn.Parameter(torch.zeros(len(charger_zones()[0])))
        self.seuils = Seuils() if ordinal else None

    def forward(self, x):
        h = self.vecteurs(x)
        return h, self.logits(h)

    def logits(self, h):
        """Prédiction de chaque zone seule."""
        return self.tete(h).squeeze(-1) + self.biais_zone

    def proba(self, logits):
        """Le CNN seul : probabilité moyenne des zones (P(classe > j) en ordinal)."""
        if self.seuils is None:
            return torch.sigmoid(logits).mean(1)
        return torch.sigmoid(logits[..., None] - self.seuils()).mean(1)


class EncodeurOrigine(Encodeur):
    contexte = False

    def __init__(self, ordinal):
        super().__init__(ordinal)
        self.cnn = nn.Sequential(bloc(2, 16), nn.MaxPool3d(2), bloc(16, 32), nn.MaxPool3d(2),
                                 bloc(32, 64), nn.MaxPool3d(2), bloc(64, 128),
                                 nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(128, 128))

    def vecteurs(self, x, zones=None):
        return self.cnn(x.flatten(0, 1)).view(*x.shape[:2], -1)


class BlocResiduel(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.branche = nn.Sequential(nn.Conv3d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm3d(c_out),
                                     nn.LeakyReLU(0.1, True),
                                     nn.Conv3d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm3d(c_out))
        nn.init.zeros_(self.branche[-1].weight)   # au départ, le bloc laisse passer son entrée
        self.raccourci = nn.Sequential(nn.Conv3d(c_in, c_out, 1, bias=False), nn.BatchNorm3d(c_out))

    def forward(self, x):
        return F.leaky_relu(self.branche(x) + self.raccourci(x), 0.1)


class EncodeurResnet(Encodeur):
    contexte = True

    def __init__(self, ordinal):
        super().__init__(ordinal)
        self.register_buffer("droite", torch.tensor([n.endswith("_D") for n in charger_zones()[0]]), False)
        self.cnn = nn.Sequential(bloc(3, 16), nn.MaxPool3d(2), BlocResiduel(16, 32), nn.MaxPool3d(2),
                                 BlocResiduel(32, 64), nn.MaxPool3d(2), BlocResiduel(64, 128))
        self.projection = nn.Linear(256, 128)

    def vecteurs(self, x, zones=None):
        droite = self.droite if zones is None else self.droite[zones]
        x = x.clone()
        x[:, droite] = x[:, droite].flip(3)   # zones droites en miroir
        h = self.cnn(x.flatten(0, 1))
        h = torch.cat([h.mean((2, 3, 4)), h.amax((2, 3, 4))], 1)
        return self.projection(h).view(*x.shape[:2], -1)


ARCHIS = {"origine": EncodeurOrigine, "resnet_bn": EncodeurResnet}


def charger_encodeur(cnn, pli):
    etat = torch.load(C.FEATURES / cnn / f"encodeur_pli{pli}.pt", map_location="cpu")
    enc = ARCHIS[etat.pop("archi")](ordinal="seuils.b1" in etat)
    enc.load_state_dict(etat)
    return enc.to(C.DEVICE).eval()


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


def entrainer_pli(args, pli, sujets, zones):
    torch.manual_seed(args.graine + int(pli))
    np.random.seed(args.graine + int(pli))
    train, val, _ = sujets_pli(sujets, args.tache, pli)
    i_tr, i_va = train["index"].to_numpy(), val["index"].to_numpy()
    y = torch.zeros(len(sujets), dtype=torch.long, device=C.DEVICE)
    y[i_tr] = torch.as_tensor(cible(train, args.tache), device=C.DEVICE)
    effectifs = torch.bincount(y[i_tr])
    poids_classe = len(i_tr) / (len(effectifs) * effectifs)

    modele = ARCHIS[args.archi](args.tache == "ordinal").to(C.DEVICE)
    opt = torch.optim.AdamW(modele.parameters(), lr=LR, weight_decay=1e-4)
    pas = EPOQUES * math.ceil(len(i_tr) / BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=pas, pct_start=0.05)
    meilleur, attente, journal = (-1, None), 0, []
    for ep in range(EPOQUES):
        modele.train()
        pertes = []
        for b in np.array_split(np.random.permutation(i_tr), math.ceil(len(i_tr) / BATCH)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, lg = modele(zones.cubes(b, decalage=2))
            seuils = modele.seuils() if modele.seuils is not None else 0
            perte = perte_cumulee(lg.float()[..., None] - seuils, y[b][:, None].expand_as(lg), poids_classe)
            opt.zero_grad()
            perte.backward()
            nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
            opt.step()
            sched.step()
            pertes.append(perte.item())
        _, lg_va = encoder_tous(modele, zones, i_va)
        with torch.no_grad():
            p = modele.proba(torch.as_tensor(lg_va, device=C.DEVICE)).cpu().numpy()
        a = auc(cible(val, args.tache), p if p.ndim == 1 else p.sum(1))
        journal.append({"epoque": ep, "perte": np.mean(pertes), "val_auc": a})
        print(f"[CNN {args.archi} {args.tache} pli {pli}] ep {ep:3d} perte {np.mean(pertes):.3f} val AUC {a:.3f}",
              flush=True)
        if a > meilleur[0]:
            meilleur, attente = (a, ep), 0
            torch.save({**modele.state_dict(), "archi": args.archi}, C.FEATURES / args.cnn / f"encodeur_pli{pli}.pt")
        else:
            attente += 1
            if attente >= PATIENCE:
                break
    pd.DataFrame(journal).to_csv(C.FEATURES / args.cnn / f"journal_pli{pli}.csv", index=False)
    return meilleur


def perte_cumulee(cumul, y, poids_classe):
    """Entropie croisée sur les logits « classe > j », pondérée par classe."""
    cibles = (y[..., None] > torch.arange(cumul.shape[-1], device=y.device)).float()
    par_sujet = F.binary_cross_entropy_with_logits(cumul, cibles, reduction="none").sum(-1)
    w = poids_classe[y]
    return (par_sujet * w).sum() / w.sum()


def entrainer(args):
    torch.backends.cudnn.benchmark = True
    (C.FEATURES / args.cnn).mkdir(parents=True, exist_ok=True)
    sujets = C.charger_sujets()
    zones = Zones(torch.from_numpy(np.load(C.PREPROCESSED / "volumes.npy")).to(C.DEVICE), ARCHIS[args.archi].contexte)
    bilan = {}
    for pli in C.PLIS_CV:
        auc_val, ep = entrainer_pli(args, pli, sujets, zones)
        exporter(args.cnn, pli, zones)
        bilan[pli] = {"archi": args.archi, "val_auc": auc_val, "meilleure_epoque": ep}
        print(f"[CNN pli {pli}] gardé : époque {ep}, val AUC {auc_val:.3f}", flush=True)
    (C.FEATURES / args.cnn / f"bilan_{args.tache}.json").write_text(json.dumps(bilan, indent=1))


def exporter(cnn, pli, zones):
    """Vecteurs des 817 sujets (format décrit dans le README)."""
    idx = np.arange(len(zones.volumes))
    feats, _ = encoder_tous(charger_encodeur(cnn, pli), zones, idx)
    np.savez_compressed(C.FEATURES / cnn / f"features_pli{pli}.npz", features=feats, index=idx,
                        zones=np.array(zones.noms), presente=np.ones(feats.shape[:2], bool))
