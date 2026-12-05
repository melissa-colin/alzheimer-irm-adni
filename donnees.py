"""Les données : sujets d'un pli, préparation d'une IRM, mesures par zone, découpe des zones."""
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import config as C

TAILLE = 40   # côté des cubes des zones


def sujets_pli(sujets, tache, pli):
    """Le pli k sert de validation, les 4 autres d'entraînement ; le test est commun."""
    s = sujets[sujets["groupe"].isin(C.CLASSES[tache])]
    hors_test = s[s["split"] != "test"]
    est_val = hors_test["pli"].astype(str) == str(pli)
    return hors_test[~est_val], hors_test[est_val], s[s["split"] == "test"]


def cible(df, tache):
    """0/1 en binaire, 0..3 (CN < sMCI < pMCI < AD) en ordinal."""
    return df["groupe"].map({c: i for i, c in enumerate(C.CLASSES[tache])}).to_numpy()


def preparer_irm(irm, masque):
    """Crâne retiré, recadrage, z-score dans le cerveau, codage en uint8."""
    irm = nib.load(irm).get_fdata(dtype=np.float32)[C.RECADRAGE]
    masque = nib.load(masque).get_fdata(dtype=np.float32)[C.RECADRAGE] > 0
    cerveau = irm[masque]
    z = np.clip((irm - cerveau.mean()) / cerveau.std(), -C.Z_CLIP, C.Z_CLIP)
    return np.where(masque, np.round((z + C.Z_CLIP) / (2 * C.Z_CLIP) * 254) + 1, 0).astype(np.uint8)


def charger_zones():
    """Noms des zones et, pour chacune, (coin de sa boîte, probabilité dans la boîte)."""
    z = np.load(C.ZONES / "zones.npz")
    noms = [str(n) for n in z["noms"]]
    return noms, [(z[f"debut_{k}"], z[f"zone_{k}"].astype(np.float32) / 100) for k in range(len(noms))]


def boite(debut, forme):
    return tuple(slice(o, o + s) for o, s in zip(debut, forme))


def mesures_zones(volumes):
    """Intensité, part de LCR et part dans le cerveau de chaque zone, pondérées par l'atlas."""
    colonnes = {}
    for nom, (debut, w) in zip(*charger_zones()):
        v = volumes[(slice(None),) + boite(debut, w.shape)]
        dans = v > 0
        poids = (dans * w).sum((1, 2, 3))
        colonnes[f"intensite__{nom}"] = (v / 255 * w).sum((1, 2, 3)) / poids
        colonnes[f"lcr__{nom}"] = ((dans & (v < C.Q_LCR)) * w).sum((1, 2, 3)) / poids
        colonnes[f"cerveau__{nom}"] = poids / w.sum()
    return pd.DataFrame(colonnes).round(4)


class Zones:
    """Découpe d'un lot d'IRM en cubes TAILLE³ : l'IRM dans la zone, la probabilité de la zone
    et, si contexte, l'IRM autour."""

    def __init__(self, volumes, contexte=False):
        self.noms, zones = charger_zones()
        self.debuts = [d for d, _ in zones]
        self.poids = [torch.as_tensor(w, device=volumes.device) for _, w in zones]
        self.volumes, self.contexte = volumes, contexte

    def cubes(self, idx, decalage=0, zones=None):
        """decalage : petite translation aléatoire (augmentation) ; zones : indices des zones (toutes par défaut)."""
        vols = self.volumes[torch.as_tensor(idx, device=self.volumes.device)]
        d = np.random.randint(-decalage, decalage + 1, 3)
        out = []
        for z in range(len(self.poids)) if zones is None else zones:
            deb, w = self.debuts[z], self.poids[z]
            lo = np.clip(deb + d, 0, np.array(vols.shape[1:]) - w.shape)
            x = vols[(slice(None),) + boite(lo, w.shape)].float() / 255
            canaux = [x * (w > 0), w.expand_as(x)] + ([x] if self.contexte else [])
            out.append(F.interpolate(torch.stack(canaux, 1), size=(TAILLE,) * 3, mode="trilinear"))
        return torch.stack(out, 1)


def charger_features(cnn, pli):
    f = np.load(C.FEATURES / cnn / f"features_pli{pli}.npz")
    ordre = np.argsort(f["index"])
    return f["features"][ordre] * f["presente"][ordre][..., None]
