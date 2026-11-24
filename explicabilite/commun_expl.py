"""Ce que partagent les scripts d'explicabilité : recharger un run (les modèles des 5 plis),
la sortie à expliquer, les sujets du test, et l'écriture des résultats.

Sortie expliquée : la tête « sans » âge/sexe (l'image seule).
- run binaire (CN/AD, ex. v1) : le logit de P(AD) ;
- run ordinal (ex. o4_zero) : le score de gravité (avant les 3 seuils CN < sMCI < pMCI < AD).
Dans les deux cas, une valeur positive pousse vers la maladie.

Les résultats vont dans runs/<nom>/explicabilite/ (ignoré par git : ils viennent des IRM ADNI).
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
from commun import C, CLASSES_ORDINALES, FEATURES, RUNS, rang  # noqa: E402
from etape3_selection import SelecteurZones, entrees_selection  # noqa: E402
from etape4_transformer import TransformerZones  # noqa: E402
from etape5_tetes import DeuxTetes, DeuxTetesOrdinales, ModeleComplet  # noqa: E402
from etape6_entrainement import charger_features  # noqa: E402


class Run:
    """Un run de model/ (config + modèles des plis) et ses sujets de test étiquetés."""

    def __init__(self, nom, device="cpu"):
        self.nom, self.device = nom, torch.device(device)
        self.cfg = SimpleNamespace(**json.loads((RUNS / nom / "config.json").read_text()))
        self.ordinal = getattr(self.cfg, "tache", "CN_AD") == "ordinal"
        self.classes = CLASSES_ORDINALES if self.ordinal else list(C.TACHES[self.cfg.tache])
        self.plis = self.cfg.plis.split(",")
        self.sujets = C.charger_sujets()
        self.zones = pd.read_csv(C.ZONES / "zones.csv")["nom"].tolist()
        etiq = self.sujets[self.sujets["groupe"].isin(self.classes)]
        self.test = etiq[etiq["split"] == "test"]
        self.hors_test = etiq[etiq["split"] != "test"]
        self.dossier = RUNS / nom / "explicabilite"
        self.dossier.mkdir(parents=True, exist_ok=True)

    def y_test(self):
        """Classe des sujets du test : 0..3 (ordinal) ou 0/1 (binaire)."""
        if self.ordinal:
            return rang(self.test)
        return (self.test["groupe"] == self.classes[1]).to_numpy().astype(int)

    def train_pli(self, pli):
        return self.hors_test[self.hors_test["pli"].astype(str) != str(pli)]

    def charger_pli(self, pli):
        """Modèle du pli (mode eval) et ses entrées pour les 817 sujets, sur le device."""
        cfg, d = self.cfg, self.device
        feats, _ = charger_features(cfg.cnn, pli, self.sujets)
        train = self.train_pli(pli)
        sel = entrees_selection(self.sujets, self.zones, getattr(cfg, "tache", "CN_AD"), pli,
                                train["index"].to_numpy())
        age = (self.sujets["age"].to_numpy() - train["age"].mean()) / train["age"].std()
        age_sexe = np.stack([age, self.sujets["sexe"].to_numpy() * 2.0 - 1], 1).astype(np.float32)
        tetes = (DeuxTetesOrdinales if self.ordinal else DeuxTetes)(cfg.d, dropout=cfg.dropout)
        modele = ModeleComplet(SelecteurZones(sel.shape[-1]),
                               TransformerZones(len(self.zones), feats.shape[-1], d=cfg.d, couches=cfg.couches,
                                                tetes=cfg.tetes, k=cfg.k, dropout=cfg.dropout), tetes)
        modele.load_state_dict(torch.load(RUNS / self.nom / f"modele_pli{pli}.pt", map_location=d))
        modele.to(d).eval()
        T = lambda a: torch.as_tensor(a, device=d).float()  # noqa: E731
        return SimpleNamespace(modele=modele, feats=T(feats), sel=T(sel), age_sexe=T(age_sexe),
                               i_test=self.test["index"].to_numpy(), i_train=train["index"].to_numpy())

    def score(self, modele, feats, sel, poids=None, resume=None):
        """Sortie expliquée (B) : logit de la tête sans âge/sexe, ou score de gravité."""
        if resume is None:
            if poids is None:
                poids = modele.selecteur(sel)
            resume = modele.transformer(feats, poids)
        tete = modele.tetes.sans
        return (tete.score(resume) if self.ordinal else tete(resume)).squeeze(-1)

    def performance(self, y, s):
        """AUC (binaire), ou moyenne des AUC CN/AD et sMCI/pMCI du score de gravité (ordinal)."""
        if not self.ordinal:
            return roc_auc_score(y, s)
        cnad, mci = np.isin(y, [0, 3]), np.isin(y, [1, 2])
        return (roc_auc_score(y[cnad] == 3, s[cnad]) + roc_auc_score(y[mci] == 2, s[mci])) / 2

    def ecrire_zones(self, methode, importance, signee=None, info=""):
        """importance [K] (plus grand = plus important) -> zones_<methode>.csv, trié."""
        df = pd.DataFrame({"zone": self.zones, "importance": importance})
        if signee is not None:
            df["signee"] = signee
        df["rang"] = df["importance"].rank(ascending=False, method="min").astype(int)
        df.sort_values("rang").to_csv(self.dossier / f"zones_{methode}.csv", index=False)
        top = ", ".join(df.sort_values("rang")["zone"].head(8))
        print(f"[{methode}] {info} top 8 : {top}", flush=True)


def ecrire_nifti(volume, chemin):
    """Volume sur la grille recadrée (160×200×168) -> NIfTI dans l'espace MNI 1 mm."""
    nib.save(nib.Nifti1Image(np.asarray(volume, np.float32), C.AFFINE), str(chemin))


def etiquettes_zones():
    """Grille recadrée : id de la zone la plus probable en chaque voxel (-1 hors zones)."""
    lab = np.asarray(nib.load(str(C.ZONES / "zones_etiquettes.nii.gz")).dataobj)[C.RECADRAGE].astype(int)
    return lab - 1   # 0 = hors zones dans le fichier, la zone i y vaut i + 1


def peindre(valeurs, etiquettes=None):
    """Une valeur par zone -> volume (chaque voxel prend la valeur de sa zone)."""
    lab = etiquettes_zones() if etiquettes is None else etiquettes
    vol = np.zeros(lab.shape, np.float32)
    vol[lab >= 0] = np.asarray(valeurs, np.float32)[lab[lab >= 0]]
    return vol
