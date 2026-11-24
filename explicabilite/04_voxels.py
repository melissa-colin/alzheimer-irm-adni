"""Explicabilité au voxel, à travers tout le modèle : CNN des zones -> sélecteur -> transformer -> tête.

Deux méthodes, avec la même référence : le cube moyen des sujets d'entraînement du pli
(une IRM à 0 imiterait du LCR, donc de l'atrophie : référence biaisée).
- ig : Integrated Gradients (Sundararajan et al. 2017), gradient moyen le long du chemin
  référence -> IRM, multiplié par (IRM - référence) ;
- gradxentree : gradient au point IRM seulement, multiplié par (IRM - référence)
  (gradient × entrée, Shrikumar et al.). Plus rapide, plus bruité ; sert de comparaison.
Seul le canal IRM est expliqué (le canal « appartenance à la zone » est le même pour tous).

Les attributions, calculées dans les cubes 40³, sont ramenées dans la boîte de chaque zone
(interpolation, puis division par le facteur de volume pour garder la somme) et ajoutées
dans la grille du cerveau. Moyenne sur les sujets du test puis sur les plis.

Sorties (runs/<nom>/explicabilite/) :
- voxels_<méthode>_abs.nii.gz : moyenne de |attribution| (où le modèle est sensible) ;
- voxels_<méthode>_<classe>.nii.gz : moyenne signée par classe (positif = pousse vers la maladie) ;
- zones_voxels_<méthode>.csv : somme des attributions de chaque zone, |.| moyen sur les sujets.

--aleatoire : même calcul avec un modèle aux poids réinitialisés (test de cohérence
d'Adebayo et al. 2018) ; une carte qui ressemble à celle du vrai modèle ne dit rien de lui.

    python explicabilite/04_voxels.py --nom v1 --device cuda:0
"""
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from commun_expl import C, FEATURES, Run, ecrire_nifti
from etape3_cnn_zones import TAILLE, EncodeurZones, Zones


def charger_encodeur(run, pli, n_zones):
    etat = torch.load(FEATURES / run.cfg.cnn / f"encodeur_pli{pli}.pt", map_location=run.device)
    enc = EncodeurZones(n_zones, ordinal="b1" in etat)
    enc.load_state_dict(etat)
    return enc.to(run.device).eval()


def reinitialiser(module):
    for m in module.modules():
        if hasattr(m, "reset_parameters") and m is not module:
            m.reset_parameters()


@torch.no_grad()
def cube_moyen(zones, indices, batch=8):
    somme = None
    for i in range(0, len(indices), batch):
        c = zones.cubes(indices[i:i + batch]).sum(0)
        somme = c if somme is None else somme + c
    return somme / len(indices)                                         # K×2×T³


def vers_cerveau(attr, zones, grille):
    """attr K×T³ (un sujet) -> volume du cerveau (somme des zones, chacune dans sa boîte)."""
    vol = torch.zeros(grille, device=attr.device)
    for k, (deb, w) in enumerate(zip(zones.debuts, zones.poids)):
        S = w.shape
        a = F.interpolate(attr[k][None, None], size=S, mode="trilinear", align_corners=False)[0, 0]
        a = a * (TAILLE ** 3 / w.numel()) * (w > 0)
        lo = [int(np.clip(deb[i], 0, grille[i] - S[i])) for i in range(3)]
        vol[lo[0]:lo[0] + S[0], lo[1]:lo[1] + S[1], lo[2]:lo[2] + S[2]] += a
    return vol


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nom", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--pas", type=int, default=24, help="pas d'intégration des Integrated Gradients")
    p.add_argument("--lot", type=int, default=4, help="pas traités ensemble (mémoire GPU)")
    p.add_argument("--max_sujets", type=int, default=0, help="0 = tout le test")
    p.add_argument("--aleatoire", action="store_true")
    args = p.parse_args()
    run = Run(args.nom, args.device)
    torch.backends.cudnn.benchmark = True
    volumes = torch.from_numpy(np.load(C.PREPROCESSED / "volumes.npy")).to(run.device)
    zones = Zones(volumes, run.device)
    K, grille, y = len(zones), tuple(C.GRILLE), run.y_test()
    if args.max_sujets:
        y = y[:args.max_sujets]
    suffixe = "_aleatoire" if args.aleatoire else ""
    methodes = ["ig", "gradxentree"]
    cartes = {m: {"abs": 0, **{c: 0 for c in range(len(run.classes))}} for m in methodes}
    par_zone = {m: [] for m in methodes}
    for pli in run.plis:
        P = run.charger_pli(pli)
        enc = charger_encodeur(run, pli, K)
        if args.aleatoire:
            torch.manual_seed(int(pli))
            reinitialiser(enc)
            reinitialiser(P.modele)
            P.modele.eval()
        ref = cube_moyen(zones, P.i_train)
        i_test = P.i_test[:len(y)]
        sommes = {m: {"abs": torch.zeros(grille, device=run.device),
                      **{c: torch.zeros(grille, device=run.device) for c in range(len(run.classes))}}
                  for m in methodes}
        zone_pli = {m: np.zeros((len(i_test), K)) for m in methodes}
        t0 = time.time()
        for n, i in enumerate(i_test):
            x = zones.cubes([i])[0]                                         # K×2×T³
            sel = P.sel[i][None]
            grad_ig = torch.zeros_like(x)
            alphas = torch.linspace(1 / args.pas, 1, args.pas, device=run.device)
            for j in range(0, args.pas, args.lot):
                a = alphas[j:j + args.lot].view(-1, 1, 1, 1, 1, 1)
                chemin = (ref[None] + a * (x - ref)[None]).requires_grad_(True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h, _ = enc(chemin)
                s = run.score(P.modele, h.float(), sel.expand(len(a), -1, -1))
                (g,) = torch.autograd.grad(s.sum(), chemin)
                grad_ig += g.sum(0) / args.pas
            # gradient au point IRM (alpha = 1, dernier pas) pour gradient × entrée
            x1 = x[None].clone().requires_grad_(True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, _ = enc(x1)
            (g1,) = torch.autograd.grad(run.score(P.modele, h.float(), sel).sum(), x1)
            ecart = (x - ref)[:, 0]
            attrs = {"ig": (ecart * grad_ig[:, 0]).float(), "gradxentree": (ecart * g1[0, :, 0]).float()}
            for m, a in attrs.items():
                zone_pli[m][n] = a.flatten(1).sum(1).cpu().numpy()
                vol = vers_cerveau(a.detach(), zones, grille)
                sommes[m]["abs"] += vol.abs()
                sommes[m][int(y[n])] += vol
            if n % 20 == 0:
                print(f"[voxels{suffixe} pli {pli}] sujet {n + 1}/{len(i_test)} "
                      f"({(time.time() - t0) / (n + 1):.1f} s/sujet)", flush=True)
        for m in methodes:
            cartes[m]["abs"] = cartes[m]["abs"] + sommes[m]["abs"].cpu().numpy() / len(i_test) / len(run.plis)
            for c in range(len(run.classes)):
                nc = max((y == c).sum(), 1)
                cartes[m][c] = cartes[m][c] + sommes[m][c].cpu().numpy() / nc / len(run.plis)
            par_zone[m].append(zone_pli[m])
    for m in methodes:
        ecrire_nifti(cartes[m]["abs"], run.dossier / f"voxels_{m}{suffixe}_abs.nii.gz")
        np.save(run.dossier / f"voxels_{m}{suffixe}_abs.npy", cartes[m]["abs"].astype(np.float32))
        for c, nom_c in enumerate(run.classes):
            ecrire_nifti(cartes[m][c], run.dossier / f"voxels_{m}{suffixe}_{nom_c}.nii.gz")
        z = np.stack(par_zone[m])                                           # plis×sujets×K
        run.ecrire_zones(f"voxels_{m}{suffixe}", np.abs(z).mean((0, 1)), z.mean((0, 1)),
                         info="|somme des attributions de la zone| ;")


if __name__ == "__main__":
    main()
