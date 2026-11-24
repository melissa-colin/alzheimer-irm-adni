"""Étape 3 (variante) : pré-entraînement auto-supervisé du CNN des zones par reconstruction masquée.

Sans aucun label, sur toutes les IRM hors test (CN, AD, sMCI, pMCI et MCI inconnus : 653
sujets) : dans chaque cube de zone (40³), on cache la moitié des 125 petits blocs de 8³
(intensité mise à 0) et le réseau doit reconstruire l'intensité des blocs cachés, à
l'intérieur de la zone. Pour deviner ce qui manque, il doit apprendre à quoi ressemble la
zone : contrastes tissu / LCR, forme, ce qui est l'information utile pour Alzheimer.
Principe des masked autoencoders, appliqué à notre CNN 3D. Les IRM du test ne sont jamais
vues, même sans label.

Option --age : une petite tête prédit aussi l'âge (connu pour tous) à partir du vecteur
de la zone, pour orienter l'encodeur vers l'atrophie liée au vieillissement.

Sortie : data/features/<sortie>/pretrain_encodeur.pt (poids du tronc convolutif), à donner
à etape3_cnn_zones.py --init pour l'ajustement supervisé pli par pli.

    python model/etape3_pretrain_reconstruction.py --sortie cnn_mae --device cuda:0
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

from commun import C, FEATURES
from etape3_cnn_zones import TAILLE, EncodeurZones, Zones

BLOC = 8          # taille des blocs masqués (TAILLE doit en être un multiple)
TAUX_MASQUE = 0.5


class Decodeur(nn.Module):
    """Carte 128×5³ du tronc -> intensité 1×40³."""

    def __init__(self, c=128):
        super().__init__()

        def monte(c_in, c_out):
            return nn.Sequential(nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
                                 nn.Conv3d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm3d(c_out),
                                 nn.LeakyReLU(0.1, True))

        self.net = nn.Sequential(monte(c, 64), monte(64, 32), monte(32, 16), nn.Conv3d(16, 1, 1))

    def forward(self, carte):
        return self.net(carte)


class AutoencodeurMasque(nn.Module):
    def __init__(self, n_zones, age=False):
        super().__init__()
        self.encodeur = EncodeurZones(n_zones)
        self.tronc = self.encodeur.features[:4]       # les 4 blocs convolutifs (40³ -> 5³)
        self.decodeur = Decodeur()
        self.tete_age = nn.Linear(self.encodeur.out_dim, 1) if age else None

    def forward(self, x):
        """x : N×2×40³ (intensité masquée, probabilité de la zone) -> (reconstruction, âge prédit)."""
        carte = self.tronc(x)
        rec = self.decodeur(carte)[:, 0]
        age = None
        if self.tete_age is not None:
            vecteur = self.encodeur.features[4:](carte)   # pooling + projection, comme à l'ajustement
            age = self.tete_age(vecteur).squeeze(-1)
        return rec, age


def masquer(x):
    """Cache TAUX_MASQUE des blocs BLOC³ de chaque cube. Renvoie (entrée masquée, masque N×40³)."""
    n, g = x.shape[0], TAILLE // BLOC
    m = (torch.rand(n, 1, g, g, g, device=x.device) < TAUX_MASQUE).float()
    m = F.interpolate(m, scale_factor=BLOC, mode="nearest")[:, 0]
    x_in = x.clone()
    x_in[:, 0] = x[:, 0] * (1 - m)
    return x_in, m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sortie", default="cnn_mae", help="sous-dossier de data/features/")
    p.add_argument("--epoques", type=int, default=40)
    p.add_argument("--batch", type=int, default=4, help="sujets par pas (× 113 zones)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--age", action="store_true", help="ajoute une tête qui prédit l'âge")
    p.add_argument("--poids-age", type=float, default=0.1)
    p.add_argument("--limite", type=int, default=None, help="nombre de sujets (test rapide)")
    p.add_argument("--graine", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    torch.manual_seed(args.graine)
    np.random.seed(args.graine)
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = True
    dossier = FEATURES / args.sortie
    dossier.mkdir(parents=True, exist_ok=True)

    sujets = C.charger_sujets()
    hors_test = sujets[sujets["split"] != "test"]
    if args.limite:
        hors_test = hors_test.head(args.limite)
    idx = hors_test["index"].to_numpy()
    age = torch.zeros(len(sujets), device=device)
    age[torch.as_tensor(idx, device=device)] = torch.as_tensor(
        ((hors_test["age"] - hors_test["age"].mean()) / hors_test["age"].std()).to_numpy(), device=device).float()
    # 5 % des sujets servent seulement à suivre la perte (pas de label en jeu)
    rng = np.random.default_rng(args.graine)
    suivi = rng.choice(idx, max(8, len(idx) // 20), replace=False)
    train = np.setdiff1d(idx, suivi)

    volumes = torch.from_numpy(np.load(C.PREPROCESSED / "volumes.npy")).to(device)
    zones = Zones(volumes, device)
    modele = AutoencodeurMasque(len(zones), age=args.age).to(device)
    opt = torch.optim.AdamW(modele.parameters(), lr=args.lr, weight_decay=0.05)
    pas = args.epoques * math.ceil(len(train) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=pas, pct_start=0.05)
    print(f"{len(train)} sujets d'entraînement + {len(suivi)} de suivi, {len(zones)} zones, "
          f"masque {TAUX_MASQUE:.0%} de blocs {BLOC}³, âge : {args.age}", flush=True)

    def perte_lot(b, entrainer):
        x = zones.cubes(b, decalage=2 if entrainer else 0).flatten(0, 1)   # (B·K)×2×40³
        x_in, m = masquer(x)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rec, age_pred = modele(x_in)
        dans = m * (x[:, 1] > 0)                                          # blocs cachés, dans la zone
        perte_rec = ((rec.float() - x[:, 0]) ** 2 * dans).sum() / dans.sum().clamp_min(1)
        perte = perte_rec
        if age_pred is not None:
            cible_age = age[torch.as_tensor(b, device=device)].repeat_interleave(len(zones))
            perte = perte + args.poids_age * F.mse_loss(age_pred.float(), cible_age)
        return perte, perte_rec

    journal, meilleure = [], float("inf")
    for ep in range(args.epoques):
        modele.train()
        t0, pertes = time.time(), []
        ordre = np.random.permutation(train)
        for i in range(0, len(ordre), args.batch):
            perte, perte_rec = perte_lot(ordre[i:i + args.batch], True)
            opt.zero_grad(set_to_none=True)
            perte.backward()
            nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
            opt.step()
            sched.step()
            pertes.append(perte_rec.item())
        modele.eval()
        with torch.no_grad():
            suivi_pertes = [perte_lot(suivi[i:i + args.batch], False)[1].item() for i in range(0, len(suivi), args.batch)]
        rec_suivi = float(np.mean(suivi_pertes))
        journal.append({"epoque": ep, "rec_train": float(np.mean(pertes)), "rec_suivi": rec_suivi,
                        "s": time.time() - t0})
        print(f"[MAE] ep {ep:3d} reconstruction train {np.mean(pertes):.5f} suivi {rec_suivi:.5f} "
              f"({time.time() - t0:.0f} s)", flush=True)
        if rec_suivi < meilleure:
            meilleure = rec_suivi
            etat = {k: v for k, v in modele.encodeur.state_dict().items() if k.startswith("features.")}
            torch.save(etat, dossier / "pretrain_encodeur.pt")
    pd.DataFrame(journal).to_csv(dossier / "journal_pretrain.csv", index=False)
    (dossier / "config_pretrain.json").write_text(json.dumps(vars(args), indent=1))
    print("tronc pré-entraîné écrit dans", dossier / "pretrain_encodeur.pt", flush=True)


if __name__ == "__main__":
    main()
