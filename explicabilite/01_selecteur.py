"""Explicabilité de l'étape 3 (sélecteur) : quelles zones le modèle choisit de regarder.

Trois mesures par zone, moyennées sur les sujets du test puis sur les 5 plis :
- selection_poids : poids moyen donné par le sélecteur (0 à 1) ;
- selection_frequence : part des sujets pour qui la zone est dans les k gardées ;
- selection_gradxpoids : |gradient de la sortie par rapport au poids × poids|, l'effet sur la
  décision d'un petit changement de poids (gradient × entrée, Shrikumar et al.). Les zones
  non gardées ont 0 : le top-k coupe leur gradient.
Les deux premières disent où le modèle regarde, pas ce qui fait sa décision : le
consensus (05_consensus.py) les garde comme référence, à côté des méthodes de décision.

    python explicabilite/01_selecteur.py --nom v1 --device cuda:0
"""
import argparse

import numpy as np
import torch

from commun_expl import Run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nom", required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    run = Run(args.nom, args.device)
    K = len(run.zones)
    poids_m, freq, gxp, gxp_signe = [], [], [], []
    for pli in run.plis:
        P = run.charger_pli(pli)
        b = torch.as_tensor(P.i_test, device=run.device)
        poids = P.modele.selecteur(P.sel[b]).detach().requires_grad_(True)
        s = run.score(P.modele, P.feats[b], None, poids=poids)
        (g,) = torch.autograd.grad(s.sum(), poids)
        gardees = P.modele.transformer.zones_gardees.cpu().numpy()
        f = np.zeros((len(b), K))
        np.put_along_axis(f, gardees, 1, axis=1)
        a = (g * poids).detach().cpu().numpy()
        poids_m.append(poids.detach().cpu().numpy().mean(0))
        freq.append(f.mean(0))
        gxp.append(np.abs(a).mean(0))
        gxp_signe.append(a.mean(0))
        print(f"[sélecteur pli {pli}] a = {P.modele.selecteur.a.item():.3f}", flush=True)
    run.ecrire_zones("selection_poids", np.mean(poids_m, 0), info="poids moyen ;")
    run.ecrire_zones("selection_frequence", np.mean(freq, 0), info="part des sujets où la zone est gardée ;")
    run.ecrire_zones("selection_gradxpoids", np.mean(gxp, 0), np.mean(gxp_signe, 0), info="|grad × poids| ;")


if __name__ == "__main__":
    main()
