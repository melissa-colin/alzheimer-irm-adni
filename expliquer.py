"""Explicabilité : dix méthodes, consensus sur le test, et rapport PDF pour une IRM.

    python expliquer.py                # tout le test -> runs/graine42/explicabilite/
    python expliquer.py essai_k8       # un autre modèle entraîné -> runs/essai_k8/explicabilite/
    python expliquer.py graine42 val   # la validation de chaque fold -> .../explicabilite_val/
    python expliquer.py graine42 verifier   # ensuite : délétion, AUC par zone, contrôle aléatoire, zones du test fort
    python predire.py --sujet 005_S_0814 --expliquer     # un patient -> .../explications/<sujet>.pdf

Méthodes : 1 fréquence de sélection, 2 gradient × poids, 3 attention brute, 4 rollout, 5 attention × gradient,
6 occlusion, 7 permutation, 8 IG sur les vecteurs, 9 IG au voxel, 10 gradient × entrée.
Les méthodes 3 à 10 votent : une zone est « de consensus » si au moins 75 % la mettent dans la première moitié
des k zones gardées. La référence des perturbations est la moyenne de l'entraînement du fold.
"""
import copy
import math
import sys
from ast import literal_eval

import matplotlib
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from captum.attr import FeatureAblation, InputXGradient, IntegratedGradients, Saliency
from matplotlib.backends.backend_pdf import PdfPages
from nilearn import plotting
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, roc_auc_score

import config as C
from donnees import TAILLE, Zones, boite, cible, sujets_pli
from modele import encoder_tous

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VOTE = ["attention_brute", "attention_rollout", "attention_gradient", "occlusion", "ig_vecteurs", "permutation",
        "ig_voxels", "gradient_entree"]
NOMS = {"frequence": "1 fréquence", "gradient_poids": "2 gradient × poids", "attention_brute": "3 attention brute",
        "attention_rollout": "4 rollout", "attention_gradient": "5 attention × gradient", "occlusion": "6 occlusion",
        "permutation": "7 permutation", "ig_vecteurs": "8 IG (vecteurs)", "ig_voxels": "9 IG (voxels)",
        "gradient_entree": "10 gradient × entrée"}


# --- les méthodes ---

def score(modele, feats, poids, ages):
    resume = modele.transformer(feats, poids)
    if ages is None:
        return modele.sans.score(resume).squeeze(-1)
    return modele.avec.score(torch.cat([resume, ages], 1)).squeeze(-1)


def attentions(modele, feats, poids):
    """Transformer refait à la main pour garder les attentions et leur gradient."""
    tr = modele.transformer
    x, garder = tr.tokens(feats, poids)
    As = []
    for couche in tr.couches:
        mha, (B, T, d) = couche.self_attn, x.shape
        q, k, v = F.linear(couche.norm1(x), mha.in_proj_weight, mha.in_proj_bias).chunk(3, -1)
        q, k, v = (t.view(B, T, mha.num_heads, -1).transpose(1, 2) for t in (q, k, v))
        A = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(d // mha.num_heads), -1)
        A.retain_grad()
        As.append(A)
        x = x + mha.out_proj((A @ v).transpose(1, 2).reshape(B, T, d))
        x = x + couche.linear2(F.gelu(couche.linear1(couche.norm2(x))))
    return tr.norme(x[:, 0]), garder, As


def par_zone(modele, feats, sel, ref, ages):
    """Méthodes 2 à 6 et 8 : une importance par zone (0 pour les zones non gardées)."""
    with torch.no_grad():
        poids = modele.poids(sel)
    f = lambda x, w, a: score(modele, x, w, a)  # noqa: E731
    res = {"gradient_poids": InputXGradient(lambda w: f(feats, w, ages)).attribute(poids)}
    resume, garder, As = attentions(modele, feats, poids)
    tete = modele.sans.score(resume) if ages is None else modele.avec.score(torch.cat([resume, ages], 1))
    tete.sum().backward()
    T = As[0].shape[-1]
    eye = torch.eye(T, device=feats.device)
    with torch.no_grad():
        roll, R = eye, eye.repeat(len(feats), 1, 1)
        for A in As:
            a = 0.5 * A.mean(1) + 0.5 * eye
            roll = a / a.sum(-1, keepdim=True) @ roll
            R = R + (A.grad * A).clamp(min=0).mean(1) @ R
        for m, cls in [("attention_brute", As[-1].mean(1)), ("attention_rollout", roll), ("attention_gradient", R)]:
            res[m] = torch.zeros_like(poids).scatter(1, garder, cls[:, 0, 1:])
    base = ref[None].expand_as(feats)
    masque = torch.arange(feats.shape[1], device=feats.device)[None, :, None].expand_as(feats[:1])
    res["occlusion"] = FeatureAblation(f).attribute(feats, baselines=base, feature_mask=masque,
                                                    additional_forward_args=(poids, ages))[:, :, 0]
    res["ig_vecteurs"] = IntegratedGradients(f).attribute(feats, baselines=base, n_steps=64, method="riemann_right",
                                                          additional_forward_args=(poids, ages)).sum(-1)
    return {m: v.detach() for m, v in res.items()}


def par_voxel(encodeur, modele, cubes, sel, ref_cube, ages):
    """Méthodes 9 et 10 à travers le CNN, pour un sujet : carte de chaque cube (canaux IRM)."""
    with torch.no_grad():
        poids = modele.poids(sel)

    def f(x, w, a):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = encodeur.vecteurs(x)
        return score(modele, h.float(), w, a)

    ig = IntegratedGradients(f).attribute(cubes, baselines=ref_cube[None], n_steps=24, method="riemann_right",
                                          internal_batch_size=4, additional_forward_args=(poids, ages))
    gx = Saliency(f).attribute(cubes, abs=False, additional_forward_args=(poids, ages)) * (cubes - ref_cube)
    return {"ig_voxels": ig[0, :, [0, 2]].sum(1).detach().float(), "gradient_entree": gx[0, :, [0, 2]].sum(1).detach().float()}


def auc(y, s):
    """Moyenne des AUC CN/AD et sMCI/pMCI du score s."""
    return np.mean([roc_auc_score(y[np.isin(y, c)] == c[1], s[np.isin(y, c)]) for c in ([0, 3], [1, 2])])


@torch.no_grad()
def permutation(modele, feats, sel, y, ages, n=20):
    """Méthode 7 : baisse d'AUC quand le vecteur d'une zone est mélangé entre les sujets."""
    rng = np.random.default_rng(0)
    poids = modele.poids(sel)
    s = lambda x: score(modele, x, poids, ages).cpu().numpy()  # noqa: E731
    perf, baisse = auc(y, s(feats)), np.zeros(feats.shape[1])
    for z in range(feats.shape[1]):
        for _ in range(n):
            x = feats.clone()
            x[:, z] = feats[torch.as_tensor(rng.permutation(len(feats)), device=feats.device), z]
            baisse[z] += (perf - auc(y, s(x))) / n
    return baisse


def vers_cerveau(attr, zones):
    """Replace la carte de chaque cube dans le cerveau."""
    vol = torch.zeros(C.GRILLE, device=attr.device)
    for k, (deb, w) in enumerate(zip(zones.debuts, zones.poids)):
        a = F.interpolate(attr[k][None, None], size=w.shape, mode="trilinear", align_corners=False)[0, 0]
        vol[boite(deb, w.shape)] += a * (TAILLE ** 3 / w.numel()) * (w > 0)
    return vol.cpu().numpy()


# --- figures ---

def image(vol):
    return nib.Nifti1Image(np.asarray(vol, np.float32), C.AFFINE)


def etiquettes_zones():
    lab = np.asarray(nib.load(str(C.ZONES / "zones_etiquettes.nii.gz")).dataobj)[C.RECADRAGE]
    return lab.astype(int) - 1


def peindre(valeurs, lab):
    return np.where(lab >= 0, np.append(np.asarray(valeurs, np.float32), 0)[lab], 0)


def planche(cartes, fond):
    centre = literal_eval(pd.read_csv(C.ZONES / "zones.csv").set_index("nom").loc["hippocampus_G", "centre_mm"])
    fig, axes = plt.subplots(len(cartes), 1, figsize=(11, 3.2 * len(cartes)))
    for ax, (titre, vol, signe) in zip(np.atleast_1d(axes), cartes):
        nz = np.abs(vol[vol != 0])
        vmax = float(np.percentile(nz, 99)) if nz.size else 1.0
        plotting.plot_stat_map(image(vol), bg_img=image(fond), cut_coords=centre, axes=ax, title=titre,
                               threshold=0.1 * vmax, vmax=vmax, cmap="RdBu_r" if signe else "YlOrRd",
                               symmetric_cbar=signe, black_bg=False, draw_cross=False, annotate=True)
    return fig


def consensus(importances, k, vote=VOTE, seuil=0.75):
    rangs = importances.abs().rank(ascending=False, method="min").astype(int)
    dans_top = rangs[vote] <= k // 2
    tab = pd.DataFrame({"part_methodes": dans_top.mean(axis=1), "rang_moyen": rangs[vote].mean(axis=1)})
    tab["statut"] = np.select([tab["part_methodes"] >= seuil, tab["part_methodes"] > 0], ["consensus", "discutée"],
                              "écartée")
    return tab.join(rangs.add_prefix("rang_")).sort_values(["part_methodes", "rang_moyen"], ascending=[False, True])


# --- tout le test (ou la validation) ---

def lots(pred, partie):
    """Pour chaque fold : son modèle, ses entrées, les cubes et les étiquettes des sujets à expliquer
    (le test, ou la validation du fold)."""
    charger = lambda df: np.load(C.PREPROCESSED / "volumes.npy", mmap_mode="r")[df["index"].to_numpy()]  # noqa: E731
    if partie == "test":
        test = sujets_pli(pred.sujets, 0)[2]
        volumes = charger(test)
        zones, par_pli = pred.entrees(volumes, test["age"].tolist(), test["sexe"].tolist())
        for P, e in zip(pred.plis, par_pli):
            yield P, e, zones, cible(test), volumes
    else:
        for k, P in enumerate(pred.plis):
            val = sujets_pli(pred.sujets, P.pli)[1]
            volumes = charger(val)
            zones, par_pli = pred.entrees(volumes, val["age"].tolist(), val["sexe"].tolist())
            yield P, par_pli[k], zones, cible(val), volumes


def expliquer_groupe(pred, partie="test"):
    dos = pred.dossier / ("explicabilite" if partie == "test" else "explicabilite_val")
    dos.mkdir(exist_ok=True)
    imp = {m: [] for m in NOMS}
    carte_ig = 0
    for P, e, zones, y, volumes in lots(pred, partie):
        ref_vec, ref_cube = pred.reference(P)
        for m, a in par_zone(P.modele, e.feats, e.sel, ref_vec, e.ages).items():
            imp[m].append(a.abs().mean(0).cpu().numpy())
        with torch.no_grad():
            poids = P.modele.poids(e.sel)
        imp["frequence"].append(torch.zeros_like(poids).scatter(1, poids.topk(P.modele.transformer.k, 1).indices, 1)
                                .mean(0).cpu().numpy())
        imp["permutation"].append(permutation(P.modele, e.feats, e.sel, y, e.ages))
        vox = {"ig_voxels": 0, "gradient_entree": 0}
        for i in range(len(y)):
            for m, a in par_voxel(P.encodeur, P.modele, zones.cubes([i]), e.sel[i:i + 1], ref_cube,
                                  e.ages[i:i + 1]).items():
                vox[m] = vox[m] + a.flatten(1).sum(1).abs().cpu().numpy() / len(y)
                if m == "ig_voxels" and partie == "test":
                    carte_ig = carte_ig + np.abs(vers_cerveau(a, zones)) / (len(y) * len(pred.plis))
        for m, v in vox.items():
            imp[m].append(v)
        print(f"fold {P.pli} expliqué", flush=True)

    importances = pd.DataFrame({m: np.mean(v, 0) for m, v in imp.items()}, index=pred.zones)
    importances.index.name = "zone"
    importances.to_csv(dos / "importances.csv")
    tab = consensus(importances, pred.plis[0].modele.transformer.k)
    tab.to_csv(dos / "consensus.csv")
    gardees = importances["frequence"] >= 0.5
    rho = importances[gardees].corr(method="spearman").rename(index=NOMS, columns=NOMS)
    rho.round(3).to_csv(dos / "accord_methodes.csv")
    print(tab.head(15).to_string())
    if partie != "test":
        return

    lab = etiquettes_zones()
    t = tab.loc[pred.zones]
    fond = np.asarray(volumes[:40], np.float32).mean(0)
    fig = planche([("part des méthodes qui mettent la zone dans leur top", peindre(t["part_methodes"], lab), False),
                   ("zones de consensus", peindre(t["statut"] == "consensus", lab), False),
                   ("|IG| au voxel, moyenne du test", carte_ig, False)], fond)
    fig.savefig(dos / "consensus_coupes.png", dpi=120)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(rho, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(rho)), rho.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(rho)), rho.index, fontsize=8)
    for (i, j), v in np.ndenumerate(rho.to_numpy()):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(dos / "accord_methodes.png", dpi=120)


# --- un patient ---

def expliquer_sujet(pred, volume, nom, age=None, sexe=None, infos=""):
    dos = pred.dossier / "explications"
    dos.mkdir(exist_ok=True)
    ages, sexes = ([age], [sexe]) if age is not None else (None, None)
    prediction = pred.predire(volume[None], ages, sexes)
    zones, par_pli = pred.entrees(volume[None], ages, sexes)
    signee, cartes = 0, {"ig_voxels": 0, "gradient_entree": 0}
    for P, e in zip(pred.plis, par_pli):
        ref_vec, ref_cube = pred.reference(P)
        a_s = e.ages if age is not None else None   # tête « avec » si l'âge et le sexe sont connus
        z = {m: a[0].cpu().numpy() for m, a in par_zone(P.modele, e.feats, e.sel, ref_vec, a_s).items()}
        for m, a in par_voxel(P.encodeur, P.modele, zones.cubes([0]), e.sel, ref_cube, a_s).items():
            z[m] = a.flatten(1).sum(1).cpu().numpy()
            cartes[m] = cartes[m] + vers_cerveau(a, zones) / len(pred.plis)
        signee = signee + pd.DataFrame(z, index=pred.zones) / len(pred.plis)
    methodes = [m for m in VOTE if m != "permutation"]   # la permutation demande un groupe de sujets
    tab = consensus(signee, pred.plis[0].modele.transformer.k, methodes)
    tab["sens"] = np.sign(signee["ig_vecteurs"])
    tab.to_csv(dos / f"{nom}_zones.csv")
    retenues = tab[tab["statut"] == "consensus"]
    with PdfPages(dos / f"{nom}.pdf") as pdf:
        fig = plt.figure(figsize=(8.3, 11.7))
        texte = [f"Explication pour {nom}", infos, "", "Prédiction (moyenne des 5 modèles) :",
                 *[f"  • {l}" for l in pred.decrire(prediction)], "", "Zones de consensus :"]
        texte += [f"  • {z} : {'vers la maladie' if r.sens > 0 else 'vers le sain'}, "
                  f"{r.part_methodes:.0%} des méthodes" for z, r in retenues.iterrows()]
        fig.text(0.06, 0.95, "\n".join(texte), va="top", fontsize=9, family="monospace")
        pdf.savefig(fig)
        haut = tab[tab["part_methodes"] > 0].head(25)
        r = haut[[f"rang_{m}" for m in methodes]].to_numpy()
        fig, ax = plt.subplots(figsize=(11.7, 8.3))
        ax.imshow(np.minimum(r, 40), cmap="viridis_r", aspect="auto")
        for (i, j), v in np.ndenumerate(r):
            ax.text(j, i, v, ha="center", va="center", fontsize=7, color="w" if v < 20 else "k")
        ax.set_xticks(range(len(methodes)), [NOMS[m] for m in methodes], rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(len(haut)), [f"{z} ({'+' if s > 0 else '−'}) {p:.0%}" for z, s, p in
                                         zip(haut.index, haut["sens"], haut["part_methodes"])], fontsize=7)
        ax.set_title("Rang de chaque zone (1 = la plus importante) ; + vers la maladie ; % des méthodes", fontsize=10)
        fig.tight_layout()
        pdf.savefig(fig)
        lab, t = etiquettes_zones(), tab.loc[pred.zones]
        pdf.savefig(planche([("IG au voxel (rouge : vers la maladie)", cartes["ig_voxels"], True),
                             ("gradient × entrée", cartes["gradient_entree"], True),
                             ("zones de consensus", peindre(t["statut"] == "consensus", lab), False)],
                            volume.astype(np.float32)))
    plt.close("all")
    print("\n".join(pred.decrire(prediction)))
    print("zones de consensus :", ", ".join(retenues.index))
    print("rapport :", dos / f"{nom}.pdf")



# --- vérification des explications (délétion, AUC par zone, contrôle aléatoire, test fort) ---

def score_cartes(pred):
    """Score des cartes de différence de chaque zone, moyenne des folds et des cartes CN/AD et sMCI/pMCI."""
    scores = pd.read_csv(C.SCORES / "zones_scores.csv").set_index("nom").loc[pred.zones]
    return pd.Series(np.mean([scores[f"score_{t}_pli{p}"] for t in C.TACHES for p in C.PLIS], 0), index=pred.zones)


def zones_test_fort(pred, val, cartes):
    cons = val["consensus"].query("statut == 'consensus'").index
    gardees = val["importances"].index[val["importances"]["frequence"] >= 0.5]
    autres = [z for z in gardees if z not in cons]
    par_d = cartes.sort_values(ascending=False).index
    rng = np.random.default_rng(0)
    tirages = {"consensus": list(cons)}
    tirages.update({f"hasard{i}": list(rng.choice(autres, len(cons), replace=False)) for i in range(5)})
    tirages["cartes"] = list(par_d[:len(cons)])
    tirages["cartes_hors_consensus"] = [z for z in par_d if z not in cons][:len(cons)]
    return tirages


@torch.no_grad()
def deletion(pred, val, cartes):
    """Retirer n zones au modèle final, au test : (a) poids de sélection mis à 0, d'autres zones prennent la
    place ; (b) vecteur remplacé par le vecteur moyen de l'entraînement. n = nombre de zones de consensus."""
    test = sujets_pli(pred.sujets, 0)[2]
    y = cible(test)
    cnad = np.isin(y, [0, 3])
    volumes = np.load(C.PREPROCESSED / "volumes.npy", mmap_mode="r")[test["index"].to_numpy()]
    _, par_pli = pred.entrees(volumes, test["age"].tolist(), test["sexe"].tolist())
    refs = [pred.reference(P)[0] for P in pred.plis]
    Z = {z: i for i, z in enumerate(pred.zones)}

    def mesure(retirees, mode):
        probas = []
        for P, e, ref in zip(pred.plis, par_pli, refs):
            idx, masque, feats = [Z[z] for z in retirees], P.modele.masque.clone(), e.feats
            if mode == "a":
                P.modele.masque[idx] = 0
            else:
                feats = feats.clone()
                feats[:, idx] = ref[idx]
            probas.append(torch.sigmoid(P.modele(feats, e.sel, e.ages)[1]).cpu().numpy())
            P.modele.masque.copy_(masque)
        p = np.mean(probas, 0)
        pr = (p > 0.5).sum(1)
        return {"kappa": cohen_kappa_score(y, pr, weights="quadratic"), "BA4": balanced_accuracy_score(y, pr),
                "AUC CN/AD": roc_auc_score(y[cnad] == 3, p[cnad].sum(1))}

    cons = val["consensus"]
    ordre = cons.sort_values(["part_methodes", "rang_moyen"], ascending=[False, True]).index
    n = int((cons["statut"] == "consensus").sum())
    utilisees = val["importances"].index[val["importances"]["frequence"] > 0]
    rng = np.random.default_rng(0)
    hasard = [list(rng.permutation(utilisees))[:n] for _ in range(20)]
    lignes = [f"## Délétion sans réentraînement (test, {n} zones de consensus de la validation)", "",
              "référence : " + ", ".join(f"{k} {v:.3f}" for k, v in mesure([], "a").items())]
    for mode, nom in [("a", "poids mis à 0"), ("b", "vecteur moyen")]:
        c, d = mesure(list(ordre[:n]), mode), mesure(list(cartes.sort_values(ascending=False).index[:n]), mode)
        h = [mesure(o, mode) for o in hasard]
        for k in c:
            hv = np.array([x[k] for x in h])
            lignes.append(f"- {nom}, {k} : consensus {c[k]:.3f}, hasard {hv.mean():.3f} "
                          f"[{hv.min():.3f} ; {hv.max():.3f}], cartes {d[k]:.3f}")
    return lignes


@torch.no_grad()
def auc_par_zone(pred):
    """AUC de chaque zone seule (tête par zone du CNN appliquée aux vecteurs du CNN final), validation de
    chaque fold, moyenne des folds."""
    aucs = []
    for P in pred.plis:
        val = sujets_pli(pred.sujets, P.pli)[1]
        volumes = np.load(C.PREPROCESSED / "volumes.npy", mmap_mode="r")[val["index"].to_numpy()]
        zones = Zones(torch.from_numpy(np.asarray(volumes)).to(C.DEVICE))
        h = encoder_tous(P.encodeur, zones, np.arange(len(val)))
        s = (P.encodeur.tete(h).squeeze(-1) + P.encodeur.biais_zone).cpu().numpy()
        aucs.append([auc(cible(val), z) for z in s.T])
    return pd.Series(np.mean(aucs, 0), index=pred.zones)


def aleatoire(module, graine=0):
    torch.manual_seed(graine)
    m = copy.deepcopy(module)
    for sous in m.modules():
        if hasattr(sous, "reset_parameters"):
            sous.reset_parameters()
    return m.eval()


def cartes_voxels(pred):
    """Cartes |IG| et |gradient × entrée| au voxel du modèle final, et |IG| d'un modèle aux poids réinitialisés,
    moyennes sur le test et les cinq folds."""
    test = sujets_pli(pred.sujets, 0)[2]
    volumes = np.load(C.PREPROCESSED / "volumes.npy", mmap_mode="r")[test["index"].to_numpy()]
    zones, par_pli = pred.entrees(volumes, test["age"].tolist(), test["sexe"].tolist())
    cartes = {"ig": 0, "gx": 0, "ig_aleatoire": 0}
    n = len(test) * len(pred.plis)
    for P, e in zip(pred.plis, par_pli):
        ref_cube = pred.reference(P)[1]
        enc_a, mod_a = aleatoire(P.encodeur), aleatoire(P.modele)
        for i in range(len(test)):
            cubes = zones.cubes([i])
            vrai = par_voxel(P.encodeur, P.modele, cubes, e.sel[i:i + 1], ref_cube, e.ages[i:i + 1])
            faux = par_voxel(enc_a, mod_a, cubes, e.sel[i:i + 1], ref_cube, e.ages[i:i + 1])
            cartes["ig"] = cartes["ig"] + np.abs(vers_cerveau(vrai["ig_voxels"], zones)) / n
            cartes["gx"] = cartes["gx"] + np.abs(vers_cerveau(vrai["gradient_entree"], zones)) / n
            cartes["ig_aleatoire"] = cartes["ig_aleatoire"] + np.abs(vers_cerveau(faux["ig_voxels"], zones)) / n
        print(f"fold {P.pli} : cartes au voxel faites", flush=True)
    return cartes


def carte_d(pred):
    """|d| de Cohen au voxel, moyenne des paires CN/AD et sMCI/pMCI, hors test."""
    test = sujets_pli(pred.sujets, 0)[2]
    hors_test = pred.sujets[~pred.sujets["index"].isin(test["index"])]
    volumes = np.load(C.PREPROCESSED / "volumes.npy", mmap_mode="r")
    d = []
    for a, b in C.TACHES.values():
        stats = []
        for g in (a, b):
            idx = hors_test.loc[hors_test["groupe"] == g, "index"].to_numpy()
            s1 = s2 = 0
            for i in range(0, len(idx), 16):
                x = np.asarray(volumes[idx[i:i + 16]], np.float64)
                s1, s2 = s1 + x.sum(0), s2 + (x ** 2).sum(0)
            m = s1 / len(idx)
            stats.append((m, s2 / len(idx) - m ** 2, len(idx)))
        (m1, v1, n1), (m2, v2, n2) = stats
        d.append(np.abs(m2 - m1) / np.sqrt((n1 * v1 + n2 * v2) / (n1 + n2 - 2) + 1e-6))
    return np.mean(d, 0)


def verifier(pred):
    """Après l'explicabilité du test et de la validation : délétion, AUC par zone, accord avec les cartes,
    contrôle aléatoire, zones du test fort -> verification.md et zones_test_fort.txt."""
    run = pred.dossier.name
    dos, dos_val = pred.dossier / "explicabilite", pred.dossier / "explicabilite_val"
    lire = lambda d: {"importances": pd.read_csv(d / "importances.csv", index_col="zone"),  # noqa: E731
                      "consensus": pd.read_csv(d / "consensus.csv", index_col=0)}
    test, val = lire(dos), lire(dos_val)
    cartes = score_cartes(pred)

    tirages = zones_test_fort(pred, val, cartes)
    (dos / "zones_test_fort.txt").write_text("".join(f"{k} {','.join(v)}\n" for k, v in tirages.items()))
    lignes = [f"# Vérification des explications, {run}", ""] + deletion(pred, val, cartes)

    grading = auc_par_zone(pred)
    imp = test["importances"].assign(grading=grading, cartes=cartes)
    gardees = imp["frequence"] >= 0.5
    rho = imp[gardees].corr(method="spearman")
    rang = test["consensus"].loc[pred.zones, "rang_moyen"]
    lignes += ["", "## AUC par zone (validation)", "",
               "- en tête : " + ", ".join(f"{z} {v:.3f}" for z, v in grading.sort_values(ascending=False)[:6].items()),
               f"- Spearman avec le rang moyen du consensus (113 zones) : {spearmanr(grading, -rang)[0]:.2f}",
               f"- Spearman avec le score des cartes (113 zones) : {spearmanr(grading, cartes)[0]:.2f}",
               "", "## Accord avec les méthodes qui votent (zones gardées, Spearman)", ""]
    for m in list(NOMS) + ["grading", "cartes"]:
        r = rho.loc[m, [v for v in VOTE if v != m]]
        lignes.append(f"- {NOMS.get(m, m)} : moyenne {r.mean():.2f} [{r.min():.2f} ; {r.max():.2f}]")

    voxels = cartes_voxels(pred)
    d = carte_d(pred)
    vus = voxels["ig"] > 0
    r_alea = spearmanr(voxels["ig"][vus], voxels["ig_aleatoire"][vus])[0]
    haut = {k: v >= np.percentile(v[vus], 95) for k, v in [("ig", voxels["ig"]), ("gx", voxels["gx"]), ("d", d)]}
    commun = haut["ig"] & haut["gx"] & haut["d"] & vus
    lignes += ["", "## Voxels", "",
               f"- top 5 % des |IG| aussi dans le top 5 % de |gradient × entrée| et de |d| : "
               f"{commun.sum() / (haut['ig'] & vus).sum():.0%}",
               f"- contrôle aléatoire : Spearman |IG| vrai / |IG| aux poids réinitialisés = {r_alea:.2f}"]
    (dos / "verification.md").write_text("\n".join(lignes) + "\n")
    print("\n".join(lignes))


if __name__ == "__main__":
    from predire import Predicteur
    run = sys.argv[1] if len(sys.argv) > 1 else "graine42"
    partie = sys.argv[2] if len(sys.argv) > 2 else "test"
    if partie == "verifier":
        verifier(Predicteur(run))
    else:
        expliquer_groupe(Predicteur(run), partie)
