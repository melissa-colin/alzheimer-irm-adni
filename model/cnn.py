"""Le CNN des zones : un CNN 3D partagé encode chaque zone en un vecteur de 128.

Entraînement pli par pli, sur le train du pli : chaque zone doit prédire seule la classe du
sujet (« grading » par patch, comme Coupé 2012 et Nguyen 2021). Le meilleur modèle est
choisi sur l'AUC de validation (probabilité moyenne des zones).
- tâche binaire : une probabilité par zone ;
- tâche ordinale : un score de gravité par zone moins 3 seuils ordonnés partagés ; l'AUC de
  validation est la moyenne des AUC CN/AD et sMCI/pMCI.
Sorties dans data/features/<cnn>/ : encodeur_pli<k>.pt et features_pli<k>.npz (format de
docs/interface_cnn_transformer.md).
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
from donnees import Zones, cible, sujets_pli

DIM = 128


def bloc(c_in, c_out, pool):
    couches = [nn.Conv3d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm3d(c_out), nn.LeakyReLU(0.1, True),
               nn.Conv3d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm3d(c_out), nn.LeakyReLU(0.1, True)]
    return nn.Sequential(*couches, *([nn.MaxPool3d(2)] if pool else []))


class EncodeurZones(nn.Module):
    """Encodeur partagé (cube 2×40³ -> vecteur DIM) et une tête par zone.

    BatchNorm plutôt qu'InstanceNorm : l'intensité moyenne d'une zone (plus de LCR) est un
    signe d'atrophie, l'InstanceNorm l'effacerait.
    """

    def __init__(self, n_zones, canaux=(16, 32, 64, 128), dim=DIM, ordinal=False):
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


def charger_encodeur(cnn, pli, n_zones, device="cpu"):
    etat = torch.load(C.FEATURES / cnn / f"encodeur_pli{pli}.pt", map_location="cpu")
    enc = EncodeurZones(n_zones, ordinal="b1" in etat)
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
    print(f"[CNN {args.tache} pli {pli}] train {effectifs.tolist()} ({', '.join(C.CLASSES[args.tache])}), "
          f"val {len(y_va)}", flush=True)

    modele = EncodeurZones(len(zones), ordinal=ordinal).to(device)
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
    zones = Zones(torch.from_numpy(np.load(C.PREPROCESSED / "volumes.npy")).to(device), device)
    bilan = {}
    for pli in args.plis.split(","):
        modele, (auc, ep) = entrainer_pli(args, pli, sujets, zones, device)
        idx = sujets["index"].to_numpy()
        feats, _ = encoder_tous(modele, zones, idx)
        np.savez_compressed(C.FEATURES / args.cnn / f"features_pli{pli}.npz", features=feats.astype(np.float32),
                            index=idx, zones=np.array(zones.noms), presente=np.ones((len(idx), len(zones)), bool))
        bilan[pli] = {"val_auc": auc, "meilleure_epoque": ep}
        print(f"[CNN pli {pli}] gardé : époque {ep}, val AUC {auc:.3f} ; features exportées", flush=True)
        (C.FEATURES / args.cnn / f"bilan_{args.tache}.json").write_text(json.dumps(bilan, indent=1))
