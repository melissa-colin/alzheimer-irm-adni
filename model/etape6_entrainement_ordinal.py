"""Étape 6 (4 classes) : sélecteur + transformer + deux têtes ordinales, pli par pli.

Même modèle que etape6_entrainement.py, mais les têtes prédisent un score de gravité et
3 seuils (CN < sMCI < pMCI < AD), entraînés sur les 4 classes hors test (≈ 575 sujets
d'entraînement par pli au lieu de 268 en CN/AD). Perte : somme des 3 entropies croisées
binaires « classe > j », pondérée par l'inverse de l'effectif de la classe du sujet.
Choix du modèle : meilleure accuracy équilibrée à 4 classes en validation (moyenne des
deux têtes) ; arrêt quand la perte de validation ne baisse plus.

    python model/etape6_entrainement_ordinal.py --nom o1 --cnn notre_cnn --device cuda:0
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score

from commun import RUNS, C, rang, sujets_pli_ordinal
from etape3_selection import SelecteurZones, entrees_selection
from etape4_transformer import TransformerZones
from etape5_tetes import DeuxTetesOrdinales, ModeleComplet
from etape6_entrainement import charger_features


def classes(logits):
    """Classe prédite = nombre de seuils franchis (P(classe > j) > 0,5)."""
    return (torch.sigmoid(logits) > 0.5).sum(-1)


def entrainer_pli(args, pli, sujets, device, dossier):
    torch.manual_seed(args.graine + int(pli))
    np.random.seed(args.graine + int(pli))
    feats, zones = charger_features(args.cnn, pli, sujets)
    train, val, test = sujets_pli_ordinal(sujets, pli)
    i_tr, i_va = train["index"].to_numpy(), val["index"].to_numpy()
    sel = entrees_selection(sujets, zones, "ordinal", pli, i_tr)
    age = (sujets["age"].to_numpy() - train["age"].mean()) / train["age"].std()
    age_sexe = np.stack([age, sujets["sexe"].to_numpy() * 2.0 - 1], 1).astype(np.float32)
    y = np.full(len(sujets), -1)
    y[i_tr], y[i_va] = rang(train), rang(val)
    effectifs = np.bincount(y[i_tr], minlength=4)
    poids_classe = len(i_tr) / (4 * effectifs)
    print(f"[ordinal pli {pli}] train {dict(zip(['CN', 'sMCI', 'pMCI', 'AD'], effectifs.tolist()))}, "
          f"val {len(i_va)}", flush=True)

    T = lambda a: torch.as_tensor(a, device=device)  # noqa: E731
    feats, sel, age_sexe, y_t = T(feats).float(), T(sel), T(age_sexe), T(y)
    poids_classe = T(poids_classe).float()
    seuils_cibles = T(np.arange(3))
    modele = ModeleComplet(SelecteurZones(sel.shape[-1]),
                           TransformerZones(len(zones), feats.shape[-1], d=args.d, couches=args.couches,
                                            tetes=args.tetes, k=args.k, dropout=args.dropout),
                           DeuxTetesOrdinales(args.d, dropout=args.dropout)).to(device)
    opt = torch.optim.AdamW(modele.parameters(), lr=args.lr, weight_decay=args.wd)

    def perte(logits, yb):
        cibles = (yb[:, None] > seuils_cibles[None]).float()          # B×3
        par_sujet = F.binary_cross_entropy_with_logits(logits, cibles, reduction="none").sum(1)
        w = poids_classe[yb]
        return (par_sujet * w).sum() / w.sum()

    @torch.no_grad()
    def predire(idx):
        modele.eval()
        b = T(idx)
        sans, avec, _ = modele(feats[b], sel[b], age_sexe[b])
        l = perte(sans, y_t[b]) + perte(avec, y_t[b]) if (y_t[b] >= 0).all() else torch.tensor(0.0)
        return (torch.sigmoid(sans).cpu().numpy(), torch.sigmoid(avec).cpu().numpy(),
                modele.transformer.zones_gardees.cpu().numpy(), modele.transformer.attention_cls().cpu().numpy(),
                l.item())

    meilleur, attente, meilleure_perte, journal = (-1.0, -1), 0, float("inf"), []
    for ep in range(args.epoques):
        modele.train()
        pertes = []
        ordre = np.random.permutation(i_tr)
        for i in range(0, len(ordre), args.batch):
            b = T(ordre[i:i + args.batch])
            f = feats[b] + args.bruit * torch.randn_like(feats[b])
            sans, avec, _ = modele(f, sel[b], age_sexe[b])
            l = perte(sans, y_t[b]) + perte(avec, y_t[b])
            opt.zero_grad(set_to_none=True)
            l.backward()
            torch.nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
            opt.step()
            pertes.append(l.item())
        ps, pa, _, _, l_va = predire(i_va)
        yv = y[i_va]
        ba_s = balanced_accuracy_score(yv, (ps > 0.5).sum(1))
        ba_a = balanced_accuracy_score(yv, (pa > 0.5).sum(1))
        journal.append({"epoque": ep, "perte": float(np.mean(pertes)), "perte_val": l_va, "ba4_sans": ba_s,
                        "ba4_avec": ba_a})
        if (ba_s + ba_a) / 2 > meilleur[0]:
            meilleur = ((ba_s + ba_a) / 2, ep)
            torch.save(modele.state_dict(), dossier / f"modele_pli{pli}.pt")
        if l_va < meilleure_perte - 1e-4:
            meilleure_perte, attente = l_va, 0
        else:
            attente += 1
            if attente >= args.patience:
                break
        if ep % 20 == 0:
            print(f"[ordinal pli {pli}] ep {ep:3d} perte {np.mean(pertes):.3f} val {l_va:.3f} "
                  f"BA4 sans {ba_s:.3f} avec {ba_a:.3f}", flush=True)
    pd.DataFrame(journal).to_csv(dossier / f"journal_pli{pli}.csv", index=False)

    modele.load_state_dict(torch.load(dossier / f"modele_pli{pli}.pt", map_location=device))
    t = modele.tetes
    sortie = {"meilleure_epoque": meilleur[1], "val_ba4_moyenne": meilleur[0], "zones": zones,
              "seuils_sans": t.sans.seuils().tolist(), "seuils_avec": t.avec.seuils().tolist()}
    for nom, df in {"val": val, "test": test}.items():
        ps, pa, gardees, attention, _ = predire(df["index"].to_numpy())
        sortie[nom] = {"index": df["index"].tolist(), "y": rang(df).tolist(), "p_cumul_sans": ps.tolist(),
                       "p_cumul_avec": pa.tolist(), "zones_gardees": gardees.tolist(),
                       "attention": np.round(attention, 4).tolist()}
    (dossier / f"predictions_pli{pli}.json").write_text(json.dumps(sortie))
    print(f"[ordinal pli {pli}] gardé ep {meilleur[1]} | val BA4 moyenne des têtes {meilleur[0]:.3f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nom", required=True)
    p.add_argument("--cnn", default="notre_cnn")
    p.add_argument("--plis", default="0,1,2,3,4")
    p.add_argument("--k", type=int, default=24)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--couches", type=int, default=2)
    p.add_argument("--tetes", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--bruit", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--epoques", type=int, default=300)
    p.add_argument("--patience", type=int, default=40)
    p.add_argument("--graine", type=int, default=42)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    dossier = RUNS / args.nom
    dossier.mkdir(parents=True, exist_ok=True)
    (dossier / "config.json").write_text(json.dumps({**vars(args), "tache": "ordinal"}, indent=1))
    sujets = C.charger_sujets()
    for pli in args.plis.split(","):
        entrainer_pli(args, pli, sujets, torch.device(args.device), dossier)


if __name__ == "__main__":
    main()
