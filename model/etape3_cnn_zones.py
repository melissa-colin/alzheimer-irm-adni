"""Étape 3 (CNN) : un CNN 3D partagé encode chaque zone en un vecteur de 128.

Pré-entraînement, pli par pli, sur le train du pli seulement : chaque zone doit prédire
seule la classe du sujet (comme le « grading » par patch de Coupé 2012 et Nguyen 2021).
Une zone peu informative a une perte élevée, mais l'encodeur partagé apprend des
descripteurs utiles à toutes. Le meilleur modèle est choisi sur la validation du pli.

Chaque zone est découpée dans sa boîte (data/zones/zones.npz), puis ramenée à un cube
TAILLE³ par interpolation pour passer toutes les zones dans un même batch. Deux canaux :
l'IRM (0 hors de la zone) et la probabilité d'appartenance de chaque voxel.

Sortie, au format de docs/interface_cnn_transformer.md :
    data/features/<sortie>/features_pli<k>.npz   (sortie = notre_cnn par défaut)
    features [817, K, 128] float32, index [817], zones [K], presente [817, K]

    python model/etape3_cnn_zones.py --tache CN_AD --plis 0,1,2,3,4 --device cuda:0
"""
import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from commun import C, FEATURES, cible, metriques, sujets_pli

TAILLE = 40
DIM = 128


# ---------------------------------------------------------------- découpe des zones
class Zones:
    """Les K zones sur le GPU, et la découpe d'un batch de sujets en K cubes TAILLE³."""

    def __init__(self, volumes, device):
        z = np.load(C.ZONES / "zones.npz")
        self.noms = [str(n) for n in z["noms"]]
        self.debuts = [tuple(int(v) for v in z[f"debut_{k}"]) for k in range(len(self.noms))]
        self.poids = [torch.as_tensor(z[f"zone_{k}"], device=device).float() / 100 for k in range(len(self.noms))]
        self.volumes = volumes
        self.dims = volumes.shape[1:]

    def __len__(self):
        return len(self.noms)

    def cubes(self, idx, decalage=0):
        """Tenseur B×K×2×TAILLE³. decalage : translation aléatoire (voxels) de l'IRM sous
        l'atlas, la même pour tout le batch (simule un petit défaut de recalage)."""
        B, K = len(idx), len(self.noms)
        out = torch.empty((B, K, 2, TAILLE, TAILLE, TAILLE), device=self.volumes.device)
        vols = self.volumes[torch.as_tensor(idx, device=self.volumes.device)]
        d = np.random.randint(-decalage, decalage + 1, 3) if decalage else np.zeros(3, int)
        for k, (deb, w) in enumerate(zip(self.debuts, self.poids)):
            lo = [int(np.clip(deb[a] + d[a], 0, self.dims[a] - w.shape[a])) for a in range(3)]
            x = vols[:, lo[0]:lo[0] + w.shape[0], lo[1]:lo[1] + w.shape[1], lo[2]:lo[2] + w.shape[2]].float() / 255
            pile = torch.stack([x * (w > 0), w.expand_as(x)], dim=1)  # B×2×boîte
            out[:, k] = F.interpolate(pile, size=(TAILLE,) * 3, mode="trilinear", align_corners=False)
        return out


# ---------------------------------------------------------------- réseau
def bloc(c_in, c_out, pool):
    couches = [nn.Conv3d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm3d(c_out), nn.LeakyReLU(0.1, True),
               nn.Conv3d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm3d(c_out), nn.LeakyReLU(0.1, True)]
    return nn.Sequential(*couches, *([nn.MaxPool3d(2)] if pool else []))


class EncodeurZones(nn.Module):
    """Encodeur partagé (cube 2×TAILLE³ -> vecteur DIM) et une tête de classification par zone.

    BatchNorm plutôt qu'InstanceNorm : l'intensité moyenne d'une zone (plus de LCR) est un
    signe d'atrophie, l'InstanceNorm l'effacerait.
    """

    def __init__(self, n_zones, canaux=(16, 32, 64, 128), dim=DIM):
        super().__init__()
        blocs, c = [], 2
        for i, c_out in enumerate(canaux):
            blocs.append(bloc(c, c_out, pool=i < len(canaux) - 1))
            c = c_out
        self.features = nn.Sequential(*blocs, nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(c, dim))
        self.tete = nn.Linear(dim, 1)
        self.biais_zone = nn.Parameter(torch.zeros(n_zones))
        self.out_dim = dim

    def forward(self, x):
        """x : B×K×2×T³ -> (vecteurs B×K×DIM, logits par zone B×K)."""
        B, K = x.shape[:2]
        h = self.features(x.flatten(0, 1)).view(B, K, -1)
        return h, self.tete(h).squeeze(-1) + self.biais_zone


# ---------------------------------------------------------------- entraînement d'un pli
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


def entrainer_pli(args, pli, sujets, zones, device):
    torch.manual_seed(args.graine + int(pli))
    np.random.seed(args.graine + int(pli))
    train, val, _ = sujets_pli(sujets, args.tache, pli)
    i_tr, i_va = train["index"].to_numpy(), val["index"].to_numpy()
    y_tr, y_va = cible(train, args.tache), cible(val, args.tache)
    y_par_index = torch.zeros(len(sujets), device=device)
    y_par_index[torch.as_tensor(i_tr, device=device)] = torch.as_tensor(y_tr, device=device)
    poids_pos = torch.tensor((y_tr == 0).sum() / (y_tr == 1).sum(), device=device)

    modele = EncodeurZones(len(zones)).to(device)
    if args.init:  # tronc pré-entraîné (etape3_pretrain_reconstruction.py)
        manquants = modele.load_state_dict(torch.load(args.init, map_location=device), strict=False)
        print(f"[CNN pli {pli}] départ depuis {args.init} (non chargés : {manquants.missing_keys})", flush=True)
    opt = torch.optim.AdamW(modele.parameters(), lr=args.lr, weight_decay=1e-4)
    pas = args.epoques * math.ceil(len(i_tr) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=pas, pct_start=0.05)
    meilleur, attente, journal = (-1.0, None), 0, []
    chemin = FEATURES / args.sortie / f"encodeur_pli{pli}.pt"
    for ep in range(args.epoques):
        modele.train()
        t0, pertes = time.time(), []
        ordre = np.random.permutation(i_tr)
        for i in range(0, len(ordre), args.batch):
            b = ordre[i:i + args.batch]
            x = zones.cubes(b, decalage=2)
            y = y_par_index[torch.as_tensor(b, device=device)][:, None].expand(-1, len(zones))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, lg = modele(x)
            perte = F.binary_cross_entropy_with_logits(lg.float(), y, pos_weight=poids_pos)
            opt.zero_grad(set_to_none=True)
            perte.backward()
            nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
            opt.step()
            sched.step()
            pertes.append(perte.item())
        # validation : probabilité du sujet = moyenne des probabilités des zones
        _, lg_va = encoder_tous(modele, zones, i_va)
        p_va = (1 / (1 + np.exp(-lg_va))).mean(1)
        m = metriques(y_va, p_va)
        journal.append({"epoque": ep, "perte": float(np.mean(pertes)), **m, "s": time.time() - t0})
        print(f"[CNN {args.tache} pli {pli}] ep {ep:3d} perte {np.mean(pertes):.3f} val BA {m['ba']:.3f} "
              f"AUC {m['auc']:.3f} ({time.time() - t0:.0f} s)", flush=True)
        if m["auc"] > meilleur[0]:
            meilleur, attente = (m["auc"], ep), 0
            torch.save(modele.state_dict(), chemin)
        else:
            attente += 1
            if attente >= args.patience:
                break
    pd.DataFrame(journal).to_csv(FEATURES / args.sortie / f"journal_pli{pli}.csv", index=False)
    modele.load_state_dict(torch.load(chemin, map_location=device))
    return modele, meilleur


def exporter(modele, zones, sujets, pli, sortie):
    """Features des 817 sujets au format docs/interface_cnn_transformer.md."""
    idx = sujets["index"].to_numpy()
    feats, _ = encoder_tous(modele, zones, idx)
    np.savez_compressed(FEATURES / sortie / f"features_pli{pli}.npz",
                        features=feats.astype(np.float32), index=idx, zones=np.array(zones.noms),
                        presente=np.ones((len(idx), len(zones)), bool))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tache", default="CN_AD", choices=list(C.TACHES))
    p.add_argument("--plis", default="0,1,2,3,4")
    p.add_argument("--epoques", type=int, default=60)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--graine", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--sortie", default="notre_cnn", help="sous-dossier de data/features/")
    p.add_argument("--init", default=None, help="poids pré-entraînés du tronc (optionnel)")
    args = p.parse_args()
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = True
    (FEATURES / args.sortie).mkdir(parents=True, exist_ok=True)
    sujets = C.charger_sujets()
    volumes = torch.from_numpy(np.load(C.PREPROCESSED / "volumes.npy")).to(device)
    zones = Zones(volumes, device)
    print(f"{len(zones)} zones, cubes {TAILLE}³", flush=True)
    bilan = {}
    for pli in args.plis.split(","):
        modele, (auc, ep) = entrainer_pli(args, pli, sujets, zones, device)
        exporter(modele, zones, sujets, pli, args.sortie)
        bilan[pli] = {"val_auc": auc, "meilleure_epoque": ep}
        print(f"[CNN pli {pli}] gardé : époque {ep}, val AUC {auc:.3f} ; features exportées", flush=True)
    (FEATURES / args.sortie / f"bilan_{args.tache}.json").write_text(json.dumps(bilan, indent=1))


if __name__ == "__main__":
    main()
