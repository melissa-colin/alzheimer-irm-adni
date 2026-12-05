"""Méthodes d'explicabilité, pour un pli et un lot de sujets (un seul ou tout le test).

Sortie expliquée : la tête « sans » âge/sexe (l'image seule) ; logit de P(AD) en binaire,
score de gravité (avant les seuils) en ordinal. Positif = vers la maladie. Référence des
perturbations : la moyenne du train du pli (une IRM ou un vecteur à 0 n'est pas « neutre »).

Par zone (B×K) :
- selection_gradxpoids : gradient × poids du sélecteur (captum InputXGradient ; Shrikumar 2017) ;
- attention_brute : attention du CLS, dernière couche (Jain et Wallace 2019 : pas une
  explication à elle seule) ;
- attention_rollout : flux d'attention à travers les couches (Abnar et Zuidema 2020) ;
- attention_gradient : attention pondérée par le gradient (Chefer et al. 2021) ;
- occlusion : vecteur d'une zone remplacé par la référence (captum FeatureAblation ; Zeiler
  et Fergus 2014) ;
- ig_features : Integrated Gradients sur les vecteurs, sommés par zone (captum ;
  Sundararajan et al. 2017).
Au voxel (B×K×40³) : ig (Integrated Gradients à travers le CNN) et gradxentree (gradient,
captum Saliency, × (IRM - référence)) ; vers_cerveau les replace dans le cerveau.
Pour un groupe : permutation (baisse d'AUC quand une zone est mélangée ; Fisher et al. 2019).
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from captum.attr import FeatureAblation, InputXGradient, IntegratedGradients, Saliency

import config as C
from donnees import TAILLE

METHODES_ZONES = ["selection_gradxpoids", "attention_brute", "attention_rollout", "attention_gradient",
                  "occlusion", "ig_features"]
METHODES_VOXELS = ["ig", "gradxentree"]


def score(modele, feats, poids, ordinal):
    """Sortie expliquée (B), à partir des vecteurs du CNN et des poids du sélecteur."""
    resume = modele.transformer(feats, poids)
    tete = modele.tetes.sans
    return (tete.score(resume) if ordinal else tete(resume)).squeeze(-1)


def attentions(modele, feats, poids):
    """Forward du transformer en gardant les attentions B×H×T×T (avec leur gradient).
    Pas de bibliothèque pour un transformer maison : on recalcule l'attention avec les
    poids des couches de PyTorch."""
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


def par_zone(modele, feats, sel, ref, ordinal):
    """Les 6 méthodes par zone -> dict méthode -> B×K (0 pour les zones non gardées)."""
    with torch.no_grad():
        poids = modele.selecteur(sel)
    sortie = lambda f, w=poids: score(modele, f, w, ordinal)  # noqa: E731
    res = {"selection_gradxpoids": InputXGradient(lambda w: score(modele, feats, w, ordinal)).attribute(poids)}

    resume, garder, As = attentions(modele, feats, poids)
    tete = modele.tetes.sans
    (tete.score(resume) if ordinal else tete(resume)).sum().backward()
    T = As[0].shape[-1]
    I = torch.eye(T, device=feats.device)
    with torch.no_grad():
        roll, R = I, I.repeat(len(feats), 1, 1)
        for A in As:
            a = 0.5 * A.mean(1) + 0.5 * I
            roll = a / a.sum(-1, keepdim=True) @ roll
            R = R + (A.grad * A).clamp(min=0).mean(1) @ R
        for meth, cls in [("attention_brute", As[-1].mean(1)), ("attention_rollout", roll), ("attention_gradient", R)]:
            res[meth] = torch.zeros_like(poids).scatter(1, garder, cls[:, 0, 1:])

    base = ref[None].expand_as(feats)
    zone_de = torch.arange(feats.shape[1], device=feats.device)[None, :, None].expand_as(feats[:1])
    res["occlusion"] = FeatureAblation(sortie).attribute(feats, baselines=base, feature_mask=zone_de,
                                                         additional_forward_args=(poids,))[:, :, 0]
    res["ig_features"] = IntegratedGradients(sortie).attribute(feats, baselines=base, n_steps=64,
                                                               method="riemann_right",
                                                               additional_forward_args=(poids,)).sum(-1)
    return {m: v.detach() for m, v in res.items()}


def par_voxel(encodeur, modele, cubes, sel, ref_cube, ordinal):
    """IG et gradient × entrée à travers le CNN, pour UN sujet -> dict méthode -> K×40³ (canal IRM)."""
    with torch.no_grad():
        poids = modele.selecteur(sel)

    def sortie(x, w):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, _ = encodeur(x)
        return score(modele, h.float(), w, ordinal)

    ig = IntegratedGradients(sortie).attribute(cubes, baselines=ref_cube[None], n_steps=24, method="riemann_right",
                                               internal_batch_size=4, additional_forward_args=(poids,))
    gx = Saliency(sortie).attribute(cubes, abs=False, additional_forward_args=(poids,)) * (cubes - ref_cube)
    irm = [0, 2] if cubes.shape[2] == 3 else [0]   # canaux qui contiennent l'IRM
    return {"ig": ig[0, :, irm].sum(1).detach().float(), "gradxentree": gx[0, :, irm].sum(1).detach().float()}


def vers_cerveau(attr, zones):
    """Attributions K×40³ d'un sujet -> volume du cerveau : chaque zone est ramenée dans sa
    boîte (interpolation, en gardant la somme) ; les zones qui se chevauchent s'ajoutent."""
    vol = torch.zeros(C.GRILLE, device=attr.device)
    for k, (deb, w) in enumerate(zip(zones.debuts, zones.poids)):
        a = F.interpolate(attr[k][None, None], size=w.shape, mode="trilinear", align_corners=False)[0, 0]
        vol[tuple(slice(o, o + s) for o, s in zip(deb, w.shape))] += a * (TAILLE ** 3 / w.numel()) * (w > 0)
    return vol.cpu().numpy()


@torch.no_grad()
def permutation(modele, feats, sel, performance, ordinal, n=20, graine=0):
    """Baisse de performance quand le vecteur d'une zone est mélangé entre les sujets -> K."""
    rng = np.random.default_rng(graine)
    poids = modele.selecteur(sel)
    perf = performance(score(modele, feats, poids, ordinal).cpu().numpy())
    baisse = np.zeros(feats.shape[1])
    for z in range(feats.shape[1]):
        for _ in range(n):
            f = feats.clone()
            f[:, z] = feats[torch.as_tensor(rng.permutation(len(feats)), device=feats.device), z]
            baisse[z] += (perf - performance(score(modele, f, poids, ordinal).cpu().numpy())) / n
    return baisse
