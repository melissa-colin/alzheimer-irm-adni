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
    """Rang de la classe : 0/1 pour une tâche binaire, 0..3 (CN < sMCI < pMCI < AD) en ordinal."""
    return df["groupe"].map({c: i for i, c in enumerate(C.CLASSES[tache])}).to_numpy()


def preparer_irm(t1, masque):
    """IRM T1 et masque du cerveau (NIfTI 181×217×181, MNI 1 mm) -> volume uint8 160×200×168 :
    crâne retiré, recadrage fixe, z-score dans le cerveau, écrêtage à ±3,5, puis 1..255."""
    t1 = nib.load(t1).get_fdata(dtype=np.float32)
    masque = nib.load(masque).get_fdata(dtype=np.float32) > 0
    if masque[C.RECADRAGE].sum() != masque.sum():
        raise ValueError("le recadrage coupe le cerveau : l'IRM est-elle bien dans l'espace MNI ?")
    t1, masque = t1[C.RECADRAGE], masque[C.RECADRAGE]
    cerveau = t1[masque]
    z = (t1 - cerveau.mean()) / (cerveau.std() + 1e-6)
    q = np.round((np.clip(z, -C.Z_CLIP, C.Z_CLIP) + C.Z_CLIP) / (2 * C.Z_CLIP) * 254) + 1
    return np.where(masque, q, 0).astype(np.uint8)


def charger_zones():
    """Noms des zones et, pour chacune, (coin de sa boîte, probabilité 0..1 dans la boîte)."""
    z = np.load(C.ZONES / "zones.npz")
    noms = [str(n) for n in z["noms"]]
    return noms, [(z[f"debut_{k}"], z[f"zone_{k}"].astype(np.float32) / 100) for k in range(len(noms))]


def mesures_zones(volumes):
    """Volumes uint8 (N×160×200×168) -> table N × (3 mesures × K zones), moyennes pondérées par
    la probabilité de la zone : intensité, part de LCR (z-score < -1,5), part dans le cerveau."""
    noms, zones = charger_zones()
    q_lcr = C.q_depuis_z(C.Z_LCR)
    colonnes = {}
    for nom, (debut, w) in zip(noms, zones):
        v = volumes[(slice(None),) + tuple(slice(o, o + s) for o, s in zip(debut, w.shape))]
        dans = v > 0
        poids = (dans * w).sum((1, 2, 3))
        colonnes[f"intensite__{nom}"] = (v.astype(np.float32) / 255 * w).sum((1, 2, 3)) / np.maximum(poids, 1e-6)
        colonnes[f"lcr__{nom}"] = ((dans & (v < q_lcr)) * w).sum((1, 2, 3)) / np.maximum(poids, 1e-6)
        colonnes[f"cerveau__{nom}"] = poids / w.sum()
    return pd.DataFrame(colonnes).round(4)


class Zones:
    """Les zones sur le device, et la découpe d'un lot d'IRM en cubes TAILLE³ (2 canaux :
    l'IRM, 0 hors de la zone, et la probabilité de la zone).
    contexte : None = ces 2 canaux ; "canal" = un 3e canal avec l'IRM autour de la zone ;
    "remplace" = l'IRM autour de la zone à la place de l'IRM masquée."""

    def __init__(self, volumes, device, contexte=None):
        self.contexte = contexte
        self.noms, zones = charger_zones()
        self.debuts = [d for d, _ in zones]
        self.poids = [torch.as_tensor(w, device=device) for _, w in zones]
        self.volumes = volumes

    def __len__(self):
        return len(self.noms)

    def cubes(self, idx, decalage=0):
        """B×K×2×TAILLE³ (3 canaux si contexte == "canal"). decalage : translation aléatoire de l'IRM sous l'atlas (augmentation)."""
        vols = self.volumes[torch.as_tensor(idx, device=self.volumes.device)]
        d = np.random.randint(-decalage, decalage + 1, 3) if decalage else np.zeros(3, int)
        out = []
        for deb, w in zip(self.debuts, self.poids):
            lo = [int(np.clip(deb[a] + d[a], 0, vols.shape[a + 1] - w.shape[a])) for a in range(3)]
            x = vols[:, lo[0]:lo[0] + w.shape[0], lo[1]:lo[1] + w.shape[1], lo[2]:lo[2] + w.shape[2]].float() / 255
            irm = x if self.contexte == "remplace" else x * (w > 0)
            pile = torch.stack([irm, w.expand_as(x)] + ([x] if self.contexte == "canal" else []), dim=1)
            out.append(F.interpolate(pile, size=(TAILLE,) * 3, mode="trilinear", align_corners=False))
        return torch.stack(out, 1)


def charger_features(cnn, pli, sujets):
    """Vecteurs du CNN (format de docs/interface_cnn_transformer.md), dans l'ordre de sujets.csv."""
    f = np.load(C.FEATURES / cnn / f"features_pli{pli}.npz")
    feats, zones = f["features"], [str(z) for z in f["zones"]]
    assert feats.ndim == 3 and len(feats) == len(sujets), "format : features [817, K, D]"
    assert np.isfinite(feats).all()
    assert zones == charger_zones()[0], "zones dans l'ordre de data/zones/zones.csv"
    ordre = np.argsort(f["index"])
    return feats[ordre] * f["presente"][ordre][..., None]
