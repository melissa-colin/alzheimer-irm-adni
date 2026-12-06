"""Méthodes d'explicabilité pour un pli et un lot de sujets.
La sortie expliquée est la tête « avec » âge/sexe, celle de l'inférence (la tête « sans » si l'âge
et le sexe sont inconnus : ages=None) ; la référence des perturbations est la
moyenne du train (une IRM à 0 ressemblerait à du liquide, donc à une perte de tissu)."""
import math

import numpy as np
import torch
import torch.nn.functional as F
from captum.attr import FeatureAblation, InputXGradient, IntegratedGradients, Saliency

import config as C
from donnees import TAILLE, boite
from model.evaluation import auc

METHODES_ZONES = ["selection_gradxpoids", "attention_brute", "attention_rollout", "attention_gradient",
                  "occlusion", "ig_features"]
METHODES_VOXELS = ["ig", "gradxentree"]


def tete(modele, resume, ages):
    if ages is None:
        return modele.sans.score(resume).squeeze(-1)
    return modele.avec.score(torch.cat([resume, ages], 1)).squeeze(-1)


def score(modele, feats, poids, ages=None):
    return tete(modele, modele.transformer(feats, poids), ages)


def attentions(modele, feats, poids):
    """Forward du transformer en gardant les attentions (recalculées pour avoir leur gradient)."""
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


def par_zone(modele, feats, sel, ref, ages=None):
    with torch.no_grad():
        poids = modele.poids(sel)
    sortie = lambda f, w, a=None: score(modele, f, w, a)  # noqa: E731
    res = {"selection_gradxpoids": InputXGradient(lambda w: score(modele, feats, w, ages)).attribute(poids)}

    resume, garder, As = attentions(modele, feats, poids)
    tete(modele, resume, ages).sum().backward()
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
                                                         additional_forward_args=(poids, ages))[:, :, 0]
    res["ig_features"] = IntegratedGradients(sortie).attribute(feats, baselines=base, n_steps=64,
                                                               method="riemann_right",
                                                               additional_forward_args=(poids, ages)).sum(-1)
    return {m: v.detach() for m, v in res.items()}


def par_voxel(encodeur, modele, cubes, sel, ref_cube, ages=None):
    """IG et gradient × entrée à travers le CNN, pour un sujet."""
    with torch.no_grad():
        poids = modele.poids(sel)

    def sortie(x, w, a=None):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, _ = encodeur(x)
        return score(modele, h.float(), w, a)

    ig = IntegratedGradients(sortie).attribute(cubes, baselines=ref_cube[None], n_steps=24, method="riemann_right",
                                               internal_batch_size=4, additional_forward_args=(poids, ages))
    gx = Saliency(sortie).attribute(cubes, abs=False, additional_forward_args=(poids, ages)) * (cubes - ref_cube)
    irm = [0, 2] if cubes.shape[2] == 3 else [0]   # canaux qui contiennent l'IRM
    return {"ig": ig[0, :, irm].sum(1).detach().float(), "gradxentree": gx[0, :, irm].sum(1).detach().float()}


def vers_cerveau(attr, zones):
    """Replace les attributions de chaque zone dans le cerveau, en gardant leur somme."""
    vol = torch.zeros(C.GRILLE, device=attr.device)
    for k, (deb, w) in enumerate(zip(zones.debuts, zones.poids)):
        a = F.interpolate(attr[k][None, None], size=w.shape, mode="trilinear", align_corners=False)[0, 0]
        vol[boite(deb, w.shape)] += a * (TAILLE ** 3 / w.numel()) * (w > 0)
    return vol.cpu().numpy()


@torch.no_grad()
def permutation(modele, feats, sel, y, ages=None, n=20):
    """Baisse d'AUC quand le vecteur d'une zone est mélangé entre les sujets."""
    rng = np.random.default_rng(0)
    poids = modele.poids(sel)
    perf = auc(y, score(modele, feats, poids, ages).cpu().numpy())
    baisse = np.zeros(feats.shape[1])
    for z in range(feats.shape[1]):
        for _ in range(n):
            f = feats.clone()
            f[:, z] = feats[torch.as_tensor(rng.permutation(len(feats)), device=feats.device), z]
            baisse[z] += (perf - auc(y, score(modele, f, poids, ages).cpu().numpy())) / n
    return baisse
