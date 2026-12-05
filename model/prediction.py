"""Prédire avec un run entraîné sur n'importe quelle IRM : moyenne des 5 modèles (un par pli)."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

import config as C
from donnees import Zones, charger_zones, mesures_zones, preparer_irm, sujets_pli
from model.cnn import charger_encodeur, encoder_tous
from model.entrainement import age_sexe, construire_modele
from model.selection import entrees_selection


class Predicteur:
    def __init__(self, nom):
        self.nom = nom
        self.cfg = C.config_run(nom)
        self.ordinal = self.cfg.tache == "ordinal"
        self.classes = C.CLASSES[self.cfg.tache]
        self.sujets = C.charger_sujets()
        self.mesures = pd.read_csv(C.MESURES / "mesures_zones.csv").set_index("index")
        self.zones = charger_zones()[0]
        self.plis = []
        for pli in C.PLIS_CV:
            modele = construire_modele(self.cfg)
            modele.load_state_dict(torch.load(C.RUNS / nom / f"modele_pli{pli}.pt", map_location="cpu"))
            self.plis.append(SimpleNamespace(pli=pli, train=sujets_pli(self.sujets, self.cfg.tache, pli)[0],
                                             encodeur=charger_encodeur(self.cfg.cnn, pli),
                                             modele=modele.to(C.DEVICE).eval()))

    def volume_sujet(self, sujet):
        ligne = self.sujets.set_index("sujet").loc[sujet]
        if (C.PREPROCESSED / "volumes.npy").exists():
            return np.load(C.PREPROCESSED / "volumes.npy", mmap_mode="r")[ligne["index"]].copy()
        return preparer_irm(C.RAW / ligne["fichier"], C.RAW / f"mask_{ligne['fichier']}")

    def entrees(self, volumes, ages=None, sexes=None):
        """Zones découpées et, pour chaque pli, vecteurs du CNN, entrées du sélecteur et âge/sexe
        (0 si inconnus)."""
        T = lambda a: torch.as_tensor(np.asarray(a), device=C.DEVICE).float()  # noqa: E731
        zones = Zones(torch.from_numpy(np.asarray(volumes)).to(C.DEVICE), self.plis[0].encodeur.contexte)
        mesures = mesures_zones(np.asarray(volumes))
        infos = pd.DataFrame({"age": ages or np.nan, "sexe": sexes or 0.5}, index=range(len(volumes)))
        par_pli = []
        for P in self.plis:
            feats, _ = encoder_tous(P.encodeur, zones, np.arange(len(volumes)))
            sel = entrees_selection(mesures, self.zones, self.cfg.tache, P.pli, self.mesures.loc[P.train["index"]])
            if self.cfg.score == "grading":
                sel[..., 0] = np.load(C.RUNS / self.nom / f"grading_pli{P.pli}.npy")
            par_pli.append(SimpleNamespace(feats=T(feats), sel=T(sel), ages=T(np.nan_to_num(age_sexe(infos, P.train)))))
        return zones, par_pli

    @torch.no_grad()
    def predire(self, volumes, ages=None, sexes=None):
        _, par_pli = self.entrees(volumes, ages, sexes)
        sorties = [P.modele(e.feats, e.sel, e.ages) for P, e in zip(self.plis, par_pli)]
        res = {}
        for i, tete in enumerate(["sans", "avec"]):
            p = np.mean([torch.sigmoid(s[i]).cpu().numpy() for s in sorties], 0)
            if self.ordinal:
                cumul = np.concatenate([np.ones((len(p), 1)), p, np.zeros((len(p), 1))], 1)
                res[tete] = {"p": p, "classe": (p > 0.5).sum(1), "gravite": p.sum(1),
                             "proba_classes": cumul[:, :-1] - cumul[:, 1:]}
            else:
                res[tete] = {"p": p, "classe": (p >= 0.5).astype(int)}
        return res

    def references(self, P):
        """Vecteur et cube moyens de chaque zone sur le train du pli (référence des explications)."""
        chemin = C.FEATURES / self.cfg.cnn / f"references_pli{P.pli}.pt"
        if not chemin.exists():
            volumes = torch.from_numpy(np.load(C.PREPROCESSED / "volumes.npy")).to(C.DEVICE)
            zones, idx = Zones(volumes, P.encodeur.contexte), P.train["index"].to_numpy()
            with torch.no_grad():
                cube = sum(zones.cubes(idx[i:i + 8]).sum(0) for i in range(0, len(idx), 8)) / len(idx)
            feats, _ = encoder_tous(P.encodeur, zones, idx)
            torch.save({"vecteur": torch.as_tensor(feats.mean(0)), "cube": cube.half().cpu()}, chemin)
        ref = torch.load(chemin, map_location=C.DEVICE)
        return ref["vecteur"].float(), ref["cube"].float()


def decrire(res, classes, ordinal):
    lignes = []
    for tete, nom in [("sans", "image seule"), ("avec", "image + âge/sexe")]:
        r = res[tete]
        classe = classes[r["classe"][0]]
        if ordinal:
            probas = ", ".join(f"{c} {q:.0%}" for c, q in zip(classes, r["proba_classes"][0]))
            lignes.append(f"{nom} : {classe} (gravité {r['gravite'][0]:.2f} sur 3 ; {probas})")
        else:
            lignes.append(f"{nom} : {classe} (P({classes[1]}) = {r['p'][0]:.0%})")
    return lignes
