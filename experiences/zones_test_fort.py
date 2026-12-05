"""Zones à retirer pour le test fort d'explicabilité (« réentraîner sans la zone »).

Si les zones « sûres » du consensus comptent vraiment, réentraîner le modèle sans elles doit
faire baisser la performance plus que retirer autant de zones tirées au hasard parmi celles
que le modèle utilise (gardées pour au moins la moitié des sujets). Inspiré de ROAR
(Hooker et al. 2019) : on réentraîne au lieu de seulement masquer.

    python experiences/zones_test_fort.py v1          # affiche : sures <zones> puis hasard<i> <zones>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # racine du dépôt
import config as C  # noqa: E402

nom = sys.argv[1]
n_hasard = int(sys.argv[2]) if len(sys.argv) > 2 else 3
dos = C.RUNS / nom / (sys.argv[3] if len(sys.argv) > 3 else "explicabilite")   # ou explicabilite_val
consensus = pd.read_csv(dos / "consensus.csv", index_col="zone")
frequence = pd.read_csv(dos / "zones_selection_frequence.csv", index_col="zone")["importance"]
sures = consensus.index[consensus["statut"] == "sûre"].tolist()
utilisees = frequence.index[frequence >= 0.5].tolist()
print("sures", ",".join(sures))
rng = np.random.default_rng(0)
for i in range(n_hasard):
    print(f"hasard{i}", ",".join(rng.choice(utilisees, len(sures), replace=False)))
