"""Étape 6 (entraînement) : sélecteur + transformer + deux têtes, pli par pli.

Lit les vecteurs du CNN (data/features/<cnn>/features_pli<k>.npz, format de
docs/interface_cnn_transformer.md) : n'importe quel CNN qui respecte ce format convient.
Pour chaque pli k : entraînement sur les 4 autres plis, choix du modèle sur le pli k
(meilleure AUC moyenne des deux têtes), arrêt si la perte de validation ne baisse plus.
Les prédictions du test et des MCI sont enregistrées mais ne servent à rien ici : elles
ne sont lues qu'une fois, par etape6_evaluation.py.

    python model/etape6_entrainement.py --nom essai1 --cnn notre_cnn --tache CN_AD --device cuda:0
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from commun import C, FEATURES, RUNS, cible, metriques, sujets_pli
from etape3_selection import SelecteurZones, entrees_selection
from etape4_transformer import TransformerZones
from etape5_tetes import DeuxTetes, ModeleComplet


def charger_features(cnn, pli, sujets):
    f = np.load(FEATURES / cnn / f"features_pli{pli}.npz", allow_pickle=False)
    feats, index, zones, presente = f["features"], f["index"], [str(z) for z in f["zones"]], f["presente"]
    assert feats.ndim == 3 and feats.shape[0] == len(sujets) == len(index), "format : features [817, K, D]"
    assert presente.shape == feats.shape[:2] and np.isfinite(feats).all()
    attendu = pd.read_csv(C.ZONES / "zones.csv")["nom"].tolist()
    assert zones == attendu, "les zones doivent suivre l'ordre de data/zones/zones.csv"
    ordre = np.argsort(index)  # range les lignes dans l'ordre de sujets.csv
    return feats[ordre] * presente[ordre][..., None], zones


def entrainer_pli(args, pli, sujets, device, dossier):
    torch.manual_seed(args.graine + int(pli))
    np.random.seed(args.graine + int(pli))
    feats, zones = charger_features(args.cnn, pli, sujets)
    train, val, test = sujets_pli(sujets, args.tache, pli)
    i_tr, i_va = train["index"].to_numpy(), val["index"].to_numpy()
    sel = entrees_selection(sujets, zones, args.tache, pli, i_tr)
    age = (sujets["age"].to_numpy() - train["age"].mean()) / train["age"].std()
    age_sexe = np.stack([age, sujets["sexe"].to_numpy() * 2.0 - 1], 1).astype(np.float32)
    y = np.zeros(len(sujets), np.float32)
    y[i_tr], y[i_va] = cible(train, args.tache), cible(val, args.tache)

    T = lambda a: torch.as_tensor(a, device=device)  # noqa: E731
    feats, sel, age_sexe, y = T(feats).float(), T(sel), T(age_sexe), T(y)
    modele = ModeleComplet(SelecteurZones(sel.shape[-1]),
                           TransformerZones(len(zones), feats.shape[-1], d=args.d, couches=args.couches,
                                            tetes=args.tetes, k=args.k, dropout=args.dropout),
                           DeuxTetes(args.d, dropout=args.dropout)).to(device)
    opt = torch.optim.AdamW(modele.parameters(), lr=args.lr, weight_decay=args.wd)
    poids_pos = T(float((y[i_tr] == 0).sum() / (y[i_tr] == 1).sum()))

    def perte(sans, avec, cibles):
        return (F.binary_cross_entropy_with_logits(sans, cibles, pos_weight=poids_pos)
                + F.binary_cross_entropy_with_logits(avec, cibles, pos_weight=poids_pos))

    @torch.no_grad()
    def predire(idx):
        modele.eval()
        b = T(idx)
        sans, avec, poids = modele(feats[b], sel[b], age_sexe[b])
        return (torch.sigmoid(sans).cpu().numpy(), torch.sigmoid(avec).cpu().numpy(), poids.cpu().numpy(),
                modele.transformer.zones_gardees.cpu().numpy(), modele.transformer.attention_cls().cpu().numpy(),
                perte(sans, avec, y[b]).item())

    meilleur, attente, meilleure_perte, journal = (-1.0, -1), 0, float("inf"), []
    for ep in range(args.epoques):
        modele.train()
        t0, pertes = time.time(), []
        ordre = np.random.permutation(i_tr)
        for i in range(0, len(ordre), args.batch):
            b = T(ordre[i:i + args.batch])
            f = feats[b] + args.bruit * torch.randn_like(feats[b])   # bruit léger sur les vecteurs
            sans, avec, _ = modele(f, sel[b], age_sexe[b])
            l = perte(sans, avec, y[b])
            opt.zero_grad(set_to_none=True)
            l.backward()
            torch.nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
            opt.step()
            pertes.append(l.item())
        ps, pa, *_, l_va = predire(i_va)
        ms, ma = metriques(y[T(i_va)].cpu().numpy(), ps), metriques(y[T(i_va)].cpu().numpy(), pa)
        auc = (ms["auc"] + ma["auc"]) / 2
        journal.append({"epoque": ep, "perte": float(np.mean(pertes)), "perte_val": l_va,
                        "ba_sans": ms["ba"], "auc_sans": ms["auc"], "ba_avec": ma["ba"], "auc_avec": ma["auc"]})
        if auc > meilleur[0]:
            meilleur = (auc, ep)
            torch.save(modele.state_dict(), dossier / f"modele_pli{pli}.pt")
        if l_va < meilleure_perte - 1e-4:
            meilleure_perte, attente = l_va, 0
        else:
            attente += 1
            if attente >= args.patience:
                break
        if ep % 20 == 0:
            print(f"[{args.tache} pli {pli}] ep {ep:3d} perte {np.mean(pertes):.3f} val {l_va:.3f} "
                  f"AUC sans {ms['auc']:.3f} avec {ma['auc']:.3f}", flush=True)
    pd.DataFrame(journal).to_csv(dossier / f"journal_pli{pli}.csv", index=False)

    modele.load_state_dict(torch.load(dossier / f"modele_pli{pli}.pt", map_location=device))
    parties = {"val": (val, args.tache), "test": (test, args.tache)}
    if args.tache == "CN_AD":  # le modèle CN/AD appliqué tel quel aux MCI (pMCI = positif)
        mci = sujets[sujets["groupe"].isin(["sMCI", "pMCI"])]
        parties["mci_test"] = (mci[mci["split"] == "test"], "sMCI_pMCI")
    sortie = {"meilleure_epoque": meilleur[1], "val_auc_moyenne": meilleur[0], "zones": zones,
              "a_selecteur": float(modele.selecteur.a.item())}
    for nom, (df, t) in parties.items():
        ps, pa, poids, gardees, attention, _ = predire(df["index"].to_numpy())
        sortie[nom] = {"index": df["index"].tolist(), "y": cible(df, t).tolist(), "p_sans": ps.tolist(),
                       "p_avec": pa.tolist(), "zones_gardees": gardees.tolist(),
                       "attention": np.round(attention, 4).tolist()}
    (dossier / f"predictions_pli{pli}.json").write_text(json.dumps(sortie))
    v = metriques(sortie["val"]["y"], sortie["val"]["p_sans"]), metriques(sortie["val"]["y"], sortie["val"]["p_avec"])
    print(f"[{args.tache} pli {pli}] gardé ep {meilleur[1]} | val BA sans {v[0]['ba']:.3f} avec {v[1]['ba']:.3f} "
          f"| AUC sans {v[0]['auc']:.3f} avec {v[1]['auc']:.3f} | a = {sortie['a_selecteur']:.2f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nom", required=True)
    p.add_argument("--cnn", default="notre_cnn", help="sous-dossier de data/features/")
    p.add_argument("--tache", default="CN_AD", choices=list(C.TACHES))
    p.add_argument("--plis", default="0,1,2,3,4")
    p.add_argument("--k", type=int, default=24, help="zones gardées par patient")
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
    (dossier / "config.json").write_text(json.dumps(vars(args), indent=1))
    sujets = C.charger_sujets()
    for pli in args.plis.split(","):
        entrainer_pli(args, pli, sujets, torch.device(args.device), dossier)


if __name__ == "__main__":
    main()
