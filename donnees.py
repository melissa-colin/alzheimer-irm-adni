"""Les données : sujets d'un pli, préparation d'une IRM, mesures par zone, découpe des zones."""
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import config as C

TAILLE = 40   # chaque zone est ramenée à un cube TAILLE³


def sujets_pli(sujets, tache, pli):
    """train, val, test d'une tâche : le pli k sert de validation, les 4 autres d'entraînement,
    le test est le même pour tous (colonne split de data/split/split_adni.txt)."""
    s = sujets[sujets["groupe"].isin(C.CLASSES[tache])]
    hors_test = s[s["split"] != "test"]
    est_val = hors_test["pli"].astype(str) == str(pli)
    return hors_test[~est_val], hors_test[est_val], s[s["split"] == "test"]


def cible(df, tache):
    """Rang de la classe : 0/1 en binaire, 0..3 (CN < sMCI < pMCI < AD) en ordinal."""
    return df["groupe"].map({c: i for i, c in enumerate(C.CLASSES[tache])}).to_numpy()


def preparer_irm(t1, masque):
    """IRM T1 et masque du cerveau (NIfTI MNI 1 mm) -> volume uint8 160×200×168 : crâne retiré,
    recadrage, z-score dans le cerveau, écrêtage à ±3,5, puis 1..255."""
    t1 = nib.load(t1).get_fdata(dtype=np.float32)[C.RECADRAGE]
    masque = nib.load(masque).get_fdata(dtype=np.float32)[C.RECADRAGE] > 0
    cerveau = t1[masque]
    z = np.clip((t1 - cerveau.mean()) / cerveau.std(), -C.Z_CLIP, C.Z_CLIP)
    return np.where(masque, np.round((z + C.Z_CLIP) / (2 * C.Z_CLIP) * 254) + 1, 0).astype(np.uint8)


def charger_zones():
    """Noms des zones et, pour chacune, (coin de sa boîte, probabilité 0..1 dans la boîte)."""
    z = np.load(C.ZONES / "zones.npz")
    noms = [str(n) for n in z["noms"]]
    return noms, [(z[f"debut_{k}"], z[f"zone_{k}"].astype(np.float32) / 100) for k in range(len(noms))]


def boite(debut, forme):
    return tuple(slice(o, o + s) for o, s in zip(debut, forme))


def mesures_zones(volumes):
    """Volumes uint8 N×160×200×168 -> table N × (3 mesures × K zones), moyennes pondérées par
    la probabilité de la zone : intensité, part de LCR, part de la zone dans le cerveau."""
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
    """Les zones sur le device, et la découpe d'un lot d'IRM en cubes TAILLE³. Canaux : l'IRM
    dans la zone (0 ailleurs), la probabilité de la zone, et si contexte l'IRM autour."""

    def __init__(self, volumes, device, contexte=False):
        self.noms, zones = charger_zones()
        self.debuts = [d for d, _ in zones]
        self.poids = [torch.as_tensor(w, device=device) for _, w in zones]
        self.volumes, self.contexte = volumes, contexte

    def cubes(self, idx, decalage=0):
        """B×K×C×TAILLE³. decalage : translation aléatoire de l'IRM sous l'atlas (augmentation)."""
        vols = self.volumes[torch.as_tensor(idx, device=self.volumes.device)]
        d = np.random.randint(-decalage, decalage + 1, 3)
        out = []
        for deb, w in zip(self.debuts, self.poids):
            lo = np.clip(deb + d, 0, np.array(vols.shape[1:]) - w.shape)
            x = vols[(slice(None),) + boite(lo, w.shape)].float() / 255
            canaux = [x * (w > 0), w.expand_as(x)] + ([x] if self.contexte else [])
            out.append(F.interpolate(torch.stack(canaux, 1), size=(TAILLE,) * 3, mode="trilinear"))
        return torch.stack(out, 1)


def charger_features(cnn, pli):
    """Vecteurs du CNN (format de docs/interface_cnn_transformer.md), dans l'ordre de sujets.csv."""
    f = np.load(C.FEATURES / cnn / f"features_pli{pli}.npz")
    ordre = np.argsort(f["index"])
    return f["features"][ordre] * f["presente"][ordre][..., None]
