"""Vecteurs des zones des 817 sujets à partir d'encodeurs déjà entraînés (sans réentraîner).

Sert quand on reçoit seulement les poids d'un CNN des zones (encodeur_pli<k>.pt) : écrit
data/features/<cnn>/features_pli<k>.npz au format de docs/interface_cnn_transformer.md, pour
ensuite entraîner le reste avec train.py --sans-cnn.

    python experiences/exporter_features.py cnn_resnet_bn
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # racine du dépôt
import config as C  # noqa: E402
from donnees import Zones  # noqa: E402
from model.cnn import charger_encodeur, encoder_tous  # noqa: E402

cnn = sys.argv[1]
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
sujets = C.charger_sujets()
volumes = torch.from_numpy(np.load(C.PREPROCESSED / "volumes.npy")).to(device)
for chemin in sorted((C.FEATURES / cnn).glob("encodeur_pli*.pt")):
    pli = chemin.stem.removeprefix("encodeur_pli")
    enc = charger_encodeur(cnn, pli, len(Zones(volumes, device)), device)
    zones = Zones(volumes, device, getattr(enc, "contexte", None))
    idx = sujets["index"].to_numpy()
    feats, _ = encoder_tous(enc, zones, idx)
    np.savez_compressed(C.FEATURES / cnn / f"features_pli{pli}.npz", features=feats.astype(np.float32), index=idx,
                        zones=np.array(zones.noms), presente=np.ones((len(idx), len(zones)), bool))
    print(f"pli {pli} : vecteurs exportés", flush=True)
