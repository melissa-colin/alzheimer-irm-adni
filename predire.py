"""Prédire avec le modèle entraîné (moyenne des 5 folds), pour un sujet du dataset ou une IRM alignée comme
celles du dataset, avec son masque du cerveau.

    python predire.py CN_AD --sujet 002_S_0295 [--expliquer]
    python predire.py ordinal --irm irm.nii.gz --masque masque.nii.gz --age 74 --sexe 1 [--expliquer]
    python predire.py CN_AD --sujet 002_S_0295 --run essai_k8     # un autre modèle entraîné (runs/CN_AD/essai_k8/)
"""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

import config as C
from donnees import Zones, charger_zones, mesures_tous, mesures_zones, preparer_irm, sujets_pli
from modele import Encodeur, Modele, age_sexe, encoder_tous, entrees_selection


class Predicteur:
    def __init__(self, tache, run="graine42"):
        self.tache, self.ordinal, self.classes = tache, tache == "ordinal", C.CLASSES[tache]
        self.dossier = C.dossier_run(tache, run)
        reglages = self.dossier / "reglages.json"
        r = json.loads(reglages.read_text()) if reglages.exists() else {}
        self.sujets = C.charger_sujets()
        self.zones = charger_zones()[0]
        volumes = np.load(C.PREPROCESSED / "volumes.npy", mmap_mode="r")
        self.mesures = mesures_tous(volumes).set_index(self.sujets["index"])
        self.plis = []
        for pli in C.PLIS:
            modele, enc = Modele(tache, r.get("k"), r.get("dropout"), r.get("variante", ""), r.get("exclure", ())), Encodeur(self.ordinal)
            modele.load_state_dict(torch.load(self.dossier / f"modele_pli{pli}.pt", map_location="cpu"))
            enc.load_state_dict(torch.load(self.dossier / f"cnn_pli{pli}.pt", map_location="cpu"))
            train = sujets_pli(self.sujets, tache, pli)[0]
            self.plis.append(SimpleNamespace(pli=pli, train=train, modele=modele.to(C.DEVICE).eval(),
                                             encodeur=enc.to(C.DEVICE).eval()))

    def entrees(self, volumes, ages=None, sexes=None):
        """Cubes des zones et, pour chaque fold, vecteurs du CNN, entrées du sélecteur et âge/sexe."""
        zones = Zones(torch.from_numpy(np.asarray(volumes)).to(C.DEVICE))
        mesures = mesures_zones(np.asarray(volumes))
        infos = pd.DataFrame({"age": ages or np.nan, "sexe": sexes or 0.5}, index=range(len(volumes)))
        par_pli = []
        for P in self.plis:
            sel = entrees_selection(mesures, self.tache, P.pli, self.mesures.loc[P.train["index"]])
            par_pli.append(SimpleNamespace(feats=encoder_tous(P.encodeur, zones, np.arange(len(volumes))),
                                           sel=torch.as_tensor(sel, device=C.DEVICE),
                                           ages=torch.as_tensor(np.nan_to_num(age_sexe(infos, P.train)),
                                                                device=C.DEVICE)))
        return zones, par_pli

    @torch.no_grad()
    def predire(self, volumes, ages=None, sexes=None):
        _, par_pli = self.entrees(volumes, ages, sexes)
        sorties = [P.modele(e.feats, e.sel, e.ages) for P, e in zip(self.plis, par_pli)]
        return {tete: np.mean([torch.sigmoid(s[i]).cpu().numpy() for s in sorties], 0)
                for i, tete in enumerate(["sans", "avec"])}

    def reference(self, P):
        """Vecteur et cube moyens de chaque zone sur l'entraînement du fold (référence des explications)."""
        chemin = self.dossier / f"reference_pli{P.pli}.pt"
        if not chemin.exists():
            volumes = torch.from_numpy(np.load(C.PREPROCESSED / "volumes.npy")).to(C.DEVICE)
            zones, idx = Zones(volumes), P.train["index"].to_numpy()
            with torch.no_grad():
                cube = sum(zones.cubes(idx[i:i + 8]).sum(0) for i in range(0, len(idx), 8)) / len(idx)
            torch.save({"vecteur": encoder_tous(P.encodeur, zones, idx).mean(0), "cube": cube.half()}, chemin)
        ref = torch.load(chemin, map_location=C.DEVICE)
        return ref["vecteur"].float(), ref["cube"].float()

    def decrire(self, p):
        lignes = []
        for tete, nom in [("sans", "image seule"), ("avec", "image, âge et sexe")]:
            q = p[tete][0]
            if self.ordinal:
                cumul = np.r_[1, q, 0]
                probas = ", ".join(f"{c} {v:.0%}" for c, v in zip(self.classes, cumul[:-1] - cumul[1:]))
                lignes.append(f"{nom} : {self.classes[(q > 0.5).sum()]} ({probas})")
            else:
                lignes.append(f"{nom} : {self.classes[int(q >= 0.5)]} (P(AD) = {q:.0%})")
        return lignes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tache", choices=["CN_AD", "ordinal"])
    p.add_argument("--sujet")
    p.add_argument("--irm")
    p.add_argument("--masque")
    p.add_argument("--age", type=float)
    p.add_argument("--sexe", type=float)
    p.add_argument("--expliquer", action="store_true", help="rapport PDF d'explication")
    p.add_argument("--run", default="graine42", help="dossier du modèle dans runs/<tâche>/")
    args = p.parse_args()
    pred = Predicteur(args.tache, args.run)
    if args.sujet:
        ligne = pred.sujets.set_index("sujet").loc[args.sujet]
        volume = np.load(C.PREPROCESSED / "volumes.npy", mmap_mode="r")[ligne["index"]].copy()
        age, sexe, nom = ligne["age"], ligne["sexe"], args.sujet
        infos = f"{args.sujet} : groupe {ligne['groupe']}, {age:.0f} ans, {ligne['split']}"
    else:
        volume, age, sexe = preparer_irm(args.irm, args.masque), args.age, args.sexe
        nom, infos = args.irm.split("/")[-1].split(".")[0], args.irm
    print(infos)
    if args.expliquer:
        from expliquer import expliquer_sujet
        expliquer_sujet(pred, volume, nom, age, sexe, infos)
    else:
        print("\n".join(pred.decrire(pred.predire(volume[None], None if age is None else [age],
                                                  None if sexe is None else [sexe]))))


if __name__ == "__main__":
    main()
