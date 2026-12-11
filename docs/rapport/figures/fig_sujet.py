"""Panneau (a) de la figure d'un patient : rang de chaque zone dans les sept méthodes qui votent."""
import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

src, out = sys.argv[1], sys.argv[2]
d = pd.read_csv(src, index_col=0)
METH = [("rang_attention_brute", "3"), ("rang_attention_rollout", "4"), ("rang_attention_gradient", "5"),
        ("rang_occlusion", "6"), ("rang_ig_vecteurs", "8"), ("rang_ig_voxels", "9"), ("rang_gradient_entree", "10")]
NOMS = {"planum_polare": "planum polare", "parahippocampal_gyrus_anterior_division": "parahippocampique ant.",
        "parahippocampal_gyrus_posterior_division": "parahippocampique post.", "hippocampus": "hippocampe",
        "amygdala": "amygdale", "lateral_ventricle": "ventricule latéral", "caudate": "noyau caudé",
        "putamen": "putamen", "thalamus": "thalamus", "temporal_occipital_fusiform_cortex": "fusiforme temporo-occ.",
        "temporal_fusiform_cortex_posterior_division": "fusiforme temporal post.",
        "heschl_s_gyrus_includes_h1_and_h2": "gyrus de Heschl", "occipital_fusiform_gyrus": "fusiforme occipital",
        "planum_temporale": "planum temporale", "cingulate_gyrus_posterior_division": "cingulaire post.", "accumbens": "accumbens"}
d = d[d["part_methodes"] >= 2 / 7 - 1e-9]   # zones dans le top k/2 d'au moins deux méthodes
lab = [f"{NOMS.get(z[:-2], z[:-2].replace('_', ' '))} {z[-1]}" for z in d.index]
R = d[[m for m, _ in METH]].to_numpy()
plt.rcParams.update({"font.family": "serif", "font.size": 7.5})
fig, ax = plt.subplots(figsize=(3.35, 0.2 * len(d) + 0.55))
ax.imshow(R, cmap="viridis_r", vmin=1, vmax=24, aspect="auto")
for i in range(R.shape[0]):
    for j in range(R.shape[1]):
        ax.text(j, i, R[i, j], ha="center", va="center", fontsize=6.5, color="white" if R[i, j] > 11 else "black")
ax.set_xticks(range(len(METH)), [n for _, n in METH])
ax.xaxis.tick_top(); ax.set_xlabel("méthode", labelpad=3); ax.xaxis.set_label_position("top")
ax.set_yticks(range(len(d)), lab)
ax.tick_params(length=0)
for i, (p, s, st) in enumerate(zip(d["part_methodes"], d["sens"], d["statut"])):
    ax.text(len(METH) - 0.4, i, f"{'+' if s > 0 else '−'} {p:.0%}".replace("%", " %"), va="center", fontsize=6.5,
            fontweight="bold" if st == "consensus" else "normal")
for s in ax.spines.values(): s.set_visible(False)
fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
