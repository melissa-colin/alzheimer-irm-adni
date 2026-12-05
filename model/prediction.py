"""Prédire avec un run entraîné, sur n'importe quelle IRM.

Le run (runs/<nom>/) garde ses 5 modèles, un par pli, et chacun son CNN des zones
(data/features/<cnn>/encodeur_pli<k>.pt). Pour une IRM : découpe des zones, vecteurs des 5
CNN, mesures par zone pour le sélecteur, puis les 5 modèles. La prédiction finale est la
moyenne des 5 (comme l'évaluation sur le test).
"""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

import config as C
from model.cnn import charger_encodeur, encoder_tous
from donnees import Zones, charger_zones, mesures_zones, preparer_irm, sujets_pli
from model.entrainement import age_sexe, construire_modele
from model.selection import entrees_selection


class Predicteur:
    def __init__(self, nom, device="cpu"):
        self.nom, self.device = nom, torch.device(device)
        self.cfg = SimpleNamespace(**json.loads((C.RUNS / nom / "config.json").read_text()))
        self.ordinal = self.cfg.tache == "ordinal"
        self.classes = C.CLASSES[self.cfg.tache]
        self.sujets = C.charger_sujets()
        self.mesures = pd.read_csv(C.MESURES / "mesures_zones.csv").set_index("index")
        self.zones = charger_zones()[0]
        self.plis = []
        for pli in self.cfg.plis.split(","):
            modele = construire_modele(self.cfg, len(self.zones))
            modele.load_state_dict(torch.load(C.RUNS / nom / f"modele_pli{pli}.pt", map_location="cpu"))
            self.plis.append(SimpleNamespace(pli=pli, train=sujets_pli(self.sujets, self.cfg.tache, pli)[0],
                                             encodeur=charger_encodeur(self.cfg.cnn, pli, len(self.zones), device),
                                             modele=modele.to(device).eval()))
        self.contexte = getattr(self.plis[0].encodeur, "contexte", None)

    def volume_sujet(self, sujet):
        """Volume préparé d'un sujet du dataset (volumes.npy s'il existe, sinon l'IRM brute)."""
        ligne = self.sujets.set_index("sujet").loc[sujet]
        if (C.PREPROCESSED / "volumes.npy").exists():
            return np.load(C.PREPROCESSED / "volumes.npy", mmap_mode="r")[ligne["index"]].copy()
        return preparer_irm(C.RAW / ligne["fichier"], C.RAW / f"mask_{ligne['fichier']}")

    def entrees(self, volumes, ages=None, sexes=None):
        """Volumes N×160×200×168 -> cubes des zones et, pour chaque pli, vecteurs du CNN,
        entrées du sélecteur et âge/sexe (0 si inconnus : la tête « avec » perd alors son sens)."""
        T = lambda a: torch.as_tensor(np.asarray(a), device=self.device).float()  # noqa: E731
        zones = Zones(torch.from_numpy(np.asarray(volumes)).to(self.device), self.device, self.contexte)
        mesures = mesures_zones(np.asarray(volumes))
        infos = pd.DataFrame({"age": ages if ages is not None else np.nan, "sexe": sexes if sexes is not None else 0.5},
                             index=range(len(volumes)))
        par_pli = []
        for P in self.plis:
            feats, _ = encoder_tous(P.encodeur, zones, np.arange(len(volumes)))
            sel = entrees_selection(mesures, self.zones, self.cfg.tache, P.pli, self.mesures.loc[P.train["index"]])
            if getattr(self.cfg, "score", "donnees") == "grading":   # score des zones appris par le CNN
                sel[..., 0] = np.load(C.RUNS / self.nom / f"grading_pli{P.pli}.npy")
            par_pli.append(SimpleNamespace(feats=T(feats), sel=T(sel),
                                           ages=T(np.nan_to_num(age_sexe(infos, P.train)))))
        return zones, par_pli

    @torch.no_grad()
    def predire(self, volumes, ages=None, sexes=None):
        """-> dict : pour chaque tête, la sortie moyenne des 5 plis (P(AD), ou P(classe > j)
        en ordinal), et pour l'ordinal la classe prédite et la probabilité de chaque classe."""
        _, par_pli = self.entrees(volumes, ages, sexes)
        res = {}
        for i, tete in enumerate(["sans", "avec"]):
            p = np.mean([torch.sigmoid(P.modele(e.feats, e.sel, e.ages)[i]).cpu().numpy()
                         for P, e in zip(self.plis, par_pli)], 0)
            res[tete] = {"p": p}
            if self.ordinal:
                cumul = np.concatenate([np.ones((len(p), 1)), p, np.zeros((len(p), 1))], 1)
                res[tete]["proba_classes"] = cumul[:, :-1] - cumul[:, 1:]     # P(CN), P(sMCI), P(pMCI), P(AD)
                res[tete]["classe"] = (p > 0.5).sum(1)
                res[tete]["gravite"] = p.sum(1)
            else:
                res[tete]["classe"] = (p >= 0.5).astype(int)
        return res

    def references(self, P):
        """Références des explications pour un pli, calculées sur son train puis gardées sur
        disque : vecteur moyen de chaque zone et cube moyen de chaque zone."""
        chemin = C.FEATURES / self.cfg.cnn / f"references_pli{P.pli}.pt"
        if not chemin.exists():
            volumes = torch.from_numpy(np.load(C.PREPROCESSED / "volumes.npy")).to(self.device)
            zones, idx = Zones(volumes, self.device, self.contexte), P.train["index"].to_numpy()
            with torch.no_grad():
                cube = sum(zones.cubes(idx[i:i + 8]).sum(0) for i in range(0, len(idx), 8)) / len(idx)
            feats, _ = encoder_tous(P.encodeur, zones, idx)
            torch.save({"vecteur": torch.as_tensor(feats.mean(0)), "cube": cube.half().cpu()}, chemin)
        ref = torch.load(chemin, map_location=self.device)
        return ref["vecteur"].float(), ref["cube"].float()


def decrire(res, classes, ordinal):
    """Texte lisible d'une prédiction (un seul sujet)."""
    lignes = []
    for tete, nom in [("sans", "image seule"), ("avec", "image + âge/sexe")]:
        r = res[tete]
        if ordinal:
            probas = ", ".join(f"{c} {q:.0%}" for c, q in zip(classes, r["proba_classes"][0]))
            lignes.append(f"{nom} : {classes[r['classe'][0]]} (gravité {r['gravite'][0]:.2f} sur 3 ; {probas})")
        else:
            lignes.append(f"{nom} : {classes[r['classe'][0]]} (P({classes[1]}) = {r['p'][0]:.0%})")
    return lignes
