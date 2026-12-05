"""Zones sûres du consensus et 3 tirages de zones au hasard, pour le test fort.

    python experiences/zones_test_fort.py cn_ad explicabilite_val
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # racine du dépôt
import config as C  # noqa: E402

dos = C.RUNS / sys.argv[1] / sys.argv[2]
consensus = pd.read_csv(dos / "consensus.csv", index_col="zone")
frequence = pd.read_csv(dos / "zones_selection_frequence.csv", index_col="zone")["importance"]
sures = consensus.index[consensus["statut"] == "sûre"]
utilisees = frequence.index[frequence >= 0.5]
print("sures", ",".join(sures))
rng = np.random.default_rng(0)
for i in range(3):
    print(f"hasard{i}", ",".join(rng.choice(utilisees, len(sures), replace=False)))
