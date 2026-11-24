"""Explicabilité au niveau des zones : ce que chaque vecteur de zone (sortie du CNN) apporte à
la décision. Le CNN est figé ici ; on perturbe ses vecteurs.

- occlusion (Zeiler et Fergus 2014) : le vecteur d'une zone est remplacé par son vecteur
  moyen sur le train du pli (pas par 0 : un vecteur nul n'est pas « neutre »), et on mesure
  le changement de la sortie, sujet par sujet. Une zone à la fois.
- ig_features (Integrated Gradients, Sundararajan et al. 2017) : gradient moyen le long du
  chemin référence (vecteurs moyens du train) -> vecteurs du sujet, multiplié par l'écart,
  sommé sur les 128 dimensions. Vérifie la complétude : somme des zones = sortie - référence.
- permutation (Fisher, Rudin et Dominici 2019) : le vecteur d'une zone est mélangé entre les
  sujets du test ; importance = baisse de l'AUC (moyenne des AUC CN/AD et sMCI/pMCI en
  ordinal). Mesure globale, sur la performance et pas sur la sortie d'un sujet.
Le sélecteur garde les mêmes zones (ses entrées ne viennent pas du CNN).

    python explicabilite/03_zones_features.py --nom v1 --device cuda:0
"""
import argparse

import numpy as np
import torch

from commun_expl import Run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nom", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--pas", type=int, default=64, help="pas d'intégration des Integrated Gradients")
    p.add_argument("--permutations", type=int, default=20)
    p.add_argument("--graine", type=int, default=0)
    args = p.parse_args()
    run = Run(args.nom, args.device)
    rng = np.random.default_rng(args.graine)
    K, y = len(run.zones), run.y_test()
    occ, occ_s, ig, ig_s, perm = [], [], [], [], []
    for pli in run.plis:
        P = run.charger_pli(pli)
        m = P.modele
        b = torch.as_tensor(P.i_test, device=run.device)
        f, sel = P.feats[b], P.sel[b]
        ref = P.feats[torch.as_tensor(P.i_train, device=run.device)].mean(0)       # K×D
        with torch.no_grad():
            poids = m.selecteur(sel)
            s0 = run.score(m, f, None, poids=poids)
            # occlusion, zone par zone
            d = torch.zeros(len(b), K, device=run.device)
            for z in range(K):
                fz = f.clone()
                fz[:, z] = ref[z]
                d[:, z] = s0 - run.score(m, fz, None, poids=poids)
            occ.append(d.abs().mean(0).cpu().numpy())
            occ_s.append(d.mean(0).cpu().numpy())
            # permutation, zone par zone
            perf0 = run.performance(y, s0.cpu().numpy())
            baisse = np.zeros(K)
            for z in range(K):
                for _ in range(args.permutations):
                    fz = f.clone()
                    fz[:, z] = f[torch.as_tensor(rng.permutation(len(b)), device=run.device), z]
                    baisse[z] += perf0 - run.performance(y, run.score(m, fz, None, poids=poids).cpu().numpy())
            perm.append(baisse / args.permutations)
        # Integrated Gradients
        grad = torch.zeros_like(f)
        for a in torch.linspace(1 / args.pas, 1, args.pas, device=run.device):   # règle des rectangles
            x = (ref + a * (f - ref)).requires_grad_(True)
            (g,) = torch.autograd.grad(run.score(m, x, None, poids=poids).sum(), x)
            grad += g / args.pas
        attr = ((f - ref) * grad).sum(-1).detach()                                  # B×K
        with torch.no_grad():
            s_ref = run.score(m, ref.expand_as(f), None, poids=poids)
        ecart = (attr.sum(1) - (s0 - s_ref)).abs().mean().item()
        ig.append(attr.abs().mean(0).cpu().numpy())
        ig_s.append(attr.mean(0).cpu().numpy())
        print(f"[zones pli {pli}] perf test {perf0:.3f} | IG : erreur de complétude moyenne {ecart:.4f} "
              f"(sortie moyenne {s0.abs().mean().item():.3f})", flush=True)
    run.ecrire_zones("occlusion", np.mean(occ, 0), np.mean(occ_s, 0), info="|changement de sortie| ;")
    run.ecrire_zones("ig_features", np.mean(ig, 0), np.mean(ig_s, 0), info="|IG| ;")
    run.ecrire_zones("permutation", np.mean(perm, 0), info="baisse de performance ;")


if __name__ == "__main__":
    main()
