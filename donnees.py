"""Sujets d'un fold, préparation d'une IRM, mesures par zone et découpe des zones en cubes."""
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import config as C

TAILLE = 40   # côté des cubes


def sujets_pli(sujets, pli, classes=C.CLASSES):
    """Le fold `pli` sert de validation, les 4 autres d'entraînement ; le test est commun."""
    s = sujets[sujets["groupe"].isin(classes)]
    hors_test = s[s["split"] != "test"]
    est_val = hors_test["pli"].astype(str) == str(pli)
    return hors_test[~est_val], hors_test[est_val], s[s["split"] == "test"]


def cible(df, classes=C.CLASSES):
    return df["groupe"].map({c: i for i, c in enumerate(classes)}).to_numpy()


def preparer_irm(irm, masque):
    """Crâne retiré, recadrage, z-score dans le cerveau, codage en uint8."""
    irm = nib.load(irm).get_fdata(dtype=np.float32)[C.RECADRAGE]
    masque = nib.load(masque).get_fdata(dtype=np.float32)[C.RECADRAGE] > 0
    cerveau = irm[masque]
    z = np.clip((irm - cerveau.mean()) / cerveau.std(), -C.Z_CLIP, C.Z_CLIP)
    return np.where(masque, np.round((z + C.Z_CLIP) / (2 * C.Z_CLIP) * 254) + 1, 0).astype(np.uint8)


def charger_zones():
    """Noms des zones et, pour chacune, (coin de sa boîte, probabilité de l'atlas dans la boîte)."""
    z = np.load(C.ZONES / "zones.npz")
    noms = [str(n) for n in z["noms"]]
    return noms, [(z[f"debut_{k}"], z[f"zone_{k}"].astype(np.float32) / 100) for k in range(len(noms))]


def boite(debut, forme):
    return tuple(slice(o, o + s) for o, s in zip(debut, forme))


def mesures_zones(volumes):
    """Intensité moyenne, part de liquide et part dans le cerveau de chaque zone."""
    colonnes = {}
    for nom, (debut, w) in zip(*charger_zones()):
        v = volumes[(slice(None),) + boite(debut, w.shape)]
        dans = v > 0
        poids = (dans * w).sum((1, 2, 3))
        colonnes[f"intensite__{nom}"] = (v / 255 * w).sum((1, 2, 3)) / poids
        colonnes[f"lcr__{nom}"] = ((dans & (v < C.Q_LCR)) * w).sum((1, 2, 3)) / poids
        colonnes[f"cerveau__{nom}"] = poids / w.sum()
    return pd.DataFrame(colonnes).round(4)


def mesures_tous(volumes):
    """Mesures de tous les sujets, par paquets de 64 pour limiter la mémoire."""
    return pd.concat([mesures_zones(np.asarray(volumes[i:i + 64])) for i in range(0, len(volumes), 64)],
                     ignore_index=True)


class Zones:
    """Découpe des IRM en cubes 40³ à 3 canaux : IRM dans la zone, probabilité de la zone, IRM de la boîte."""

    def __init__(self, volumes):
        self.noms, zones = charger_zones()
        self.debuts = [d for d, _ in zones]
        self.poids = [torch.as_tensor(w, device=volumes.device) for _, w in zones]
        self.volumes = volumes

    def cubes(self, idx, decalage=0, zones=None):
        vols = self.volumes[torch.as_tensor(idx, device=self.volumes.device)]
        d = np.random.randint(-decalage, decalage + 1, 3)   # petite translation (augmentation)
        out = []
        for z in range(len(self.poids)) if zones is None else zones:
            deb, w = self.debuts[z], self.poids[z]
            lo = np.clip(deb + d, 0, np.array(vols.shape[1:]) - w.shape)
            x = vols[(slice(None),) + boite(lo, w.shape)].float() / 255
            out.append(F.interpolate(torch.stack([x * (w > 0), w.expand_as(x), x], 1), size=(TAILLE,) * 3,
                                     mode="trilinear"))
        return torch.stack(out, 1)
