"""Explicabilité de l'étape 4 (transformer) : trois lectures de l'attention entre zones.

- attention_brute : attention du CLS vers chaque zone, dernière couche, moyenne des têtes.
  Simple, mais l'attention seule n'est pas une explication (Jain et Wallace 2019) : elle
  ignore les couches précédentes et la taille des vecteurs.
- attention_rollout (Abnar et Zuidema 2020) : on multiplie les matrices d'attention des
  couches (moyenne des têtes, plus l'identité pour le résidu, lignes renormalisées) et on
  lit la ligne du CLS : la part de chaque zone dans le résumé final.
- attention_gradient (Chefer et al. 2021, règle des couches d'attention) : chaque matrice
  est pondérée par le gradient de la sortie, on garde la partie positive (moyenne des têtes),
  et on propage R <- R + Ā·R. Tient compte de la décision, pas seulement du flux.
Les zones non gardées par le sélecteur ont 0. Moyenne sur les sujets du test et les plis.

L'attention est recalculée à la main avec les poids des couches (même résultat que
nn.MultiheadAttention, vérifié au début) pour garder le gradient par tête.

    python explicabilite/02_transformer.py --nom v1 --device cuda:0
"""
import argparse
import math

import numpy as np
import torch
import torch.nn.functional as F

from commun_expl import Run


def attention_manuelle(mha, h):
    """Même calcul que nn.MultiheadAttention (batch_first, sans masque) -> (sortie, A B×H×T×T)."""
    B, T, d = h.shape
    H = mha.num_heads
    q, k, v = F.linear(h, mha.in_proj_weight, mha.in_proj_bias).chunk(3, -1)
    q, k, v = (t.view(B, T, H, d // H).transpose(1, 2) for t in (q, k, v))
    A = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(d // H), -1)
    return mha.out_proj((A @ v).transpose(1, 2).reshape(B, T, d)), A


def passe(tr, feats, poids):
    """Forward du transformer qui renvoie aussi les attentions (avec gradient) et les zones gardées."""
    k = min(tr.k, feats.shape[1])
    garder = poids.topk(k, dim=1).indices
    f = torch.gather(feats, 1, garder[..., None].expand(-1, -1, feats.shape[-1]))
    w = torch.gather(poids, 1, garder)[..., None]
    x = torch.cat([tr.cls.expand(len(f), -1, -1), tr.proj(f) * w + tr.emb_zone(garder)], 1)
    attentions = []
    for bloc in tr.blocs:
        h, A = attention_manuelle(bloc.attn, bloc.n1(x))
        A.retain_grad()
        attentions.append(A)
        x = x + h
        x = x + bloc.mlp(bloc.n2(x))
    return tr.norme(x[:, 0]), garder, attentions


def vers_zones(valeurs, garder, K):
    """valeurs B×k (tokens gardés) -> B×K (0 pour les zones non gardées)."""
    out = torch.zeros(len(valeurs), K, device=valeurs.device)
    return out.scatter(1, garder, valeurs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nom", required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    run = Run(args.nom, args.device)
    K = len(run.zones)
    res = {"attention_brute": [], "attention_rollout": [], "attention_gradient": []}
    for pli in run.plis:
        P = run.charger_pli(pli)
        m = P.modele
        b = torch.as_tensor(P.i_test, device=run.device)
        with torch.no_grad():
            poids = m.selecteur(P.sel[b])
            attendu = run.score(m, P.feats[b], None, poids=poids)
            brute_ref = m.transformer.attention_cls()
        resume, garder, As = passe(m.transformer, P.feats[b], poids)
        s = run.score(m, None, None, resume=resume)
        assert torch.allclose(s, attendu, atol=1e-4), "l'attention recalculée ne redonne pas la sortie"
        s.sum().backward()
        T = As[0].shape[-1]
        I = torch.eye(T, device=run.device)
        with torch.no_grad():
            brute = As[-1].mean(1)[:, 0, 1:]
            assert torch.allclose(brute, brute_ref, atol=1e-4)
            roll = I.expand(len(b), T, T)
            R = I.expand(len(b), T, T).clone()
            for A in As:
                a = 0.5 * A.mean(1) + 0.5 * I
                roll = (a / a.sum(-1, keepdim=True)) @ roll
                Abar = (A.grad * A).clamp(min=0).mean(1)
                R = R + Abar @ R
            res["attention_brute"].append(vers_zones(brute, garder, K).mean(0).cpu().numpy())
            res["attention_rollout"].append(vers_zones(roll[:, 0, 1:], garder, K).mean(0).cpu().numpy())
            res["attention_gradient"].append(vers_zones(R[:, 0, 1:], garder, K).mean(0).cpu().numpy())
        print(f"[transformer pli {pli}] {len(b)} sujets, {T - 1} zones gardées par sujet", flush=True)
    for meth, v in res.items():
        run.ecrire_zones(meth, np.mean(v, 0))


if __name__ == "__main__":
    main()
