"""Zones à retirer pour le test fort (« réentraîner sans la zone », comme ROAR, Hooker 2019).

Si les zones sûres du consensus comptent vraiment, réentraîner le modèle sans elles doit
coûter plus que retirer autant de zones tirées au hasard parmi celles que le modèle utilise
(gardées pour au moins la moitié des sujets).

    python experiences/zones_test_fort.py v1 explicabilite_val   # « sures <zones> » puis « hasard<i> <zones> »
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # racine du dépôt
import config as C  # noqa: E402

dos = C.RUNS / sys.argv[1] / sys.argv[2]   # explicabilite (test) ou explicabilite_val
consensus = pd.read_csv(dos / "consensus.csv", index_col="zone")
frequence = pd.read_csv(dos / "zones_selection_frequence.csv", index_col="zone")["importance"]
sures = consensus.index[consensus["statut"] == "sûre"]
utilisees = frequence.index[frequence >= 0.5]
print("sures", ",".join(sures))
rng = np.random.default_rng(0)
for i in range(3):
    print(f"hasard{i}", ",".join(rng.choice(utilisees, len(sures), replace=False)))
