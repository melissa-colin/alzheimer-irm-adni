"""Entraînement du sélecteur + transformer + deux têtes, pli par pli, sur les vecteurs d'un CNN.

N'importe quel CNN qui respecte docs/interface_cnn_transformer.md convient (--cnn).
Pour chaque pli k : entraînement sur les 4 autres plis, choix du modèle sur le pli k (AUC
moyenne des deux têtes en binaire, accuracy équilibrée à 4 classes en ordinal), arrêt quand
la perte de validation ne baisse plus. Les prédictions du test sont enregistrées mais ne
sont lues qu'une fois, par eval.py.

Pertes : entropie croisée binaire (positifs pondérés par n0/n1) ; en ordinal, somme des 3
entropies croisées « classe > j », pondérée par l'inverse de l'effectif de la classe.
"""
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import config as C
from donnees import charger_features, charger_zones, cible, sujets_pli
from model.selection import SelecteurZones, entrees_selection
from model.tetes import DeuxTetes, ModeleComplet
from model.transformer import TransformerZones


def construire_modele(cfg, n_zones, dim_cnn=128, n_entrees=7):
    """cfg.exclure (optionnel) : zones interdites au modèle, séparées par des virgules."""
    masque = None
    if getattr(cfg, "exclure", None):
        exclues = cfg.exclure.split(",")
        masque = torch.tensor([0.0 if z in exclues else 1.0 for z in charger_zones()[0]])
        assert (masque == 0).sum() == len(exclues), "zone inconnue dans --exclure"
    return ModeleComplet(SelecteurZones(n_entrees, libre=getattr(cfg, "selecteur", "apriori") == "libre"),
                         TransformerZones(n_zones, dim_cnn, d=cfg.d, couches=cfg.couches, tetes=cfg.tetes, k=cfg.k,
                                          dropout=cfg.dropout),
                         DeuxTetes(cfg.d, dropout=cfg.dropout, ordinal=cfg.tache == "ordinal"), masque)


def age_sexe(sujets, train):
    """Âge centré-réduit sur le train du pli et sexe en ±1."""
    age = (sujets["age"].to_numpy() - train["age"].mean()) / train["age"].std()
    return np.stack([age, sujets["sexe"].to_numpy() * 2.0 - 1], 1).astype(np.float32)


def score_grading(cfg, pli, sujets, feats):
    """Score de pertinence appris : AUC de chaque zone seule (tête par zone du CNN) sur le
    train du pli, ramenée à 0..1 (0 = pas mieux que le hasard, 1 = la meilleure zone)."""
    etat = torch.load(C.FEATURES / cfg.cnn / f"encodeur_pli{pli}.pt", map_location="cpu")
    train = sujets_pli(sujets, cfg.tache, pli)[0]
    s = feats[train["index"]] @ etat["tete.weight"][0].numpy() + etat["tete.bias"].item() + etat["biais_zone"].numpy()
    y = cible(train, cfg.tache)
    if cfg.tache == "ordinal":   # gravité de la zone : moyenne des AUC CN/AD et sMCI/pMCI
        cnad, mci = np.isin(y, [0, 3]), np.isin(y, [1, 2])
        auc = np.array([(roc_auc_score(y[cnad] == 3, z[cnad]) + roc_auc_score(y[mci] == 2, z[mci])) / 2 for z in s.T])
    else:
        auc = np.array([roc_auc_score(y, z) for z in s.T])
    return np.clip((auc - 0.5) / (auc.max() - 0.5), 0, 1).astype(np.float32)


def donnees_pli(cfg, pli, sujets):
    """Entrées du modèle pour les 817 sujets : vecteurs du CNN, entrées du sélecteur, âge/sexe.
    cfg.score = « grading » : le score de pertinence des zones vient du CNN (score_grading)
    au lieu des cartes de différence ; il est gardé dans runs/<nom>/ pour les prédictions."""
    zones = charger_zones()[0]
    train = sujets_pli(sujets, cfg.tache, pli)[0]
    mesures = pd.read_csv(C.MESURES / "mesures_zones.csv").set_index("index")
    sel = entrees_selection(mesures.loc[sujets["index"]], zones, cfg.tache, pli, mesures.loc[train["index"]])
    feats = charger_features(cfg.cnn, pli, sujets)
    if getattr(cfg, "score", "donnees") == "grading":
        sel[..., 0] = score_grading(cfg, pli, sujets, feats)
        np.save(C.RUNS / cfg.nom / f"grading_pli{pli}.npy", sel[0, :, 0])
    return feats, sel, age_sexe(sujets, train)


def perte(logits, y, poids_classe):
    if logits.dim() == 1:  # binaire
        return F.binary_cross_entropy_with_logits(logits, y.float(), pos_weight=poids_classe[1] / poids_classe[0])
    cibles = (y[:, None] > torch.arange(3, device=y.device)).float()
    w = poids_classe[y]
    return (F.binary_cross_entropy_with_logits(logits, cibles, reduction="none").sum(1) * w).sum() / w.sum()


def score_validation(y, p):
    """AUC (binaire, p : B) ou accuracy équilibrée à 4 classes (ordinal, p : B×3 probabilités cumulées)."""
    return roc_auc_score(y, p) if p.ndim == 1 else balanced_accuracy_score(y, (p > 0.5).sum(1))


def entrainer_pli(args, pli, sujets, device, dossier):
    torch.manual_seed(args.graine + int(pli))
    np.random.seed(args.graine + int(pli))
    feats, sel, ages = donnees_pli(args, pli, sujets)
    train, val, test = sujets_pli(sujets, args.tache, pli)
    i_tr, i_va = train["index"].to_numpy(), val["index"].to_numpy()
    y = np.zeros(len(sujets), int)
    y[i_tr], y[i_va] = cible(train, args.tache), cible(val, args.tache)
    effectifs = np.bincount(y[i_tr])

    T = lambda a: torch.as_tensor(a, device=device)  # noqa: E731
    feats, sel, ages, y_t = T(feats).float(), T(sel), T(ages), T(y)
    poids_classe = T(len(i_tr) / (len(effectifs) * effectifs)).float()
    modele = construire_modele(args, feats.shape[1], feats.shape[-1], sel.shape[-1]).to(device)
    opt = torch.optim.AdamW(modele.parameters(), lr=args.lr, weight_decay=args.wd)

    @torch.no_grad()
    def predire(idx):
        modele.eval()
        b = T(idx)
        sans, avec, _ = modele(feats[b], sel[b], ages[b])
        return torch.sigmoid(sans).cpu().numpy(), torch.sigmoid(avec).cpu().numpy(), sans, avec

    meilleur, attente, meilleure_perte, journal = (-1.0, -1), 0, float("inf"), []
    for ep in range(args.epoques):
        modele.train()
        pertes = []
        ordre = np.random.permutation(i_tr)
        for i in range(0, len(ordre), args.batch):
            b = T(ordre[i:i + args.batch])
            f = feats[b] + args.bruit * torch.randn_like(feats[b])   # bruit léger sur les vecteurs
            sans, avec, _ = modele(f, sel[b], ages[b])
            l = perte(sans, y_t[b], poids_classe) + perte(avec, y_t[b], poids_classe)
            opt.zero_grad(set_to_none=True)
            l.backward()
            torch.nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
            opt.step()
            pertes.append(l.item())
        ps, pa, sans, avec = predire(i_va)
        l_va = (perte(sans, y_t[T(i_va)], poids_classe) + perte(avec, y_t[T(i_va)], poids_classe)).item()
        s_sans, s_avec = score_validation(y[i_va], ps), score_validation(y[i_va], pa)
        journal.append({"epoque": ep, "perte": np.mean(pertes), "perte_val": l_va, "val_sans": s_sans,
                        "val_avec": s_avec})
        if (s_sans + s_avec) / 2 > meilleur[0]:
            meilleur = ((s_sans + s_avec) / 2, ep)
            torch.save(modele.state_dict(), dossier / f"modele_pli{pli}.pt")
        if l_va < meilleure_perte - 1e-4:
            meilleure_perte, attente = l_va, 0
        else:
            attente += 1
            if attente >= args.patience:
                break
        if ep % 20 == 0:
            print(f"[{args.tache} pli {pli}] ep {ep:3d} perte {np.mean(pertes):.3f} val {l_va:.3f} "
                  f"score val sans {s_sans:.3f} avec {s_avec:.3f}", flush=True)
    pd.DataFrame(journal).to_csv(dossier / f"journal_pli{pli}.csv", index=False)

    modele.load_state_dict(torch.load(dossier / f"modele_pli{pli}.pt", map_location=device))
    parties = {"val": (val, args.tache), "test": (test, args.tache)}
    if args.tache == "CN_AD":  # le modèle CN/AD appliqué tel quel aux MCI (pMCI = positif)
        mci = sujets[sujets["groupe"].isin(["sMCI", "pMCI"]) & (sujets["split"] == "test")]
        parties["mci_test"] = (mci, "sMCI_pMCI")
    sortie = {"meilleure_epoque": meilleur[1], "score_val": meilleur[0], "a_selecteur": modele.selecteur.a.item()}
    for nom, (df, t) in parties.items():
        ps, pa, _, _ = predire(df["index"].to_numpy())
        sortie[nom] = {"index": df["index"].tolist(), "y": cible(df, t).tolist(), "p_sans": ps.tolist(),
                       "p_avec": pa.tolist()}
    (dossier / f"predictions_pli{pli}.json").write_text(json.dumps(sortie))
    print(f"[{args.tache} pli {pli}] gardé ep {meilleur[1]} | score val moyen des têtes {meilleur[0]:.3f} "
          f"| a = {sortie['a_selecteur']:.2f}", flush=True)


def entrainer(args):
    dossier = C.RUNS / args.nom
    dossier.mkdir(parents=True, exist_ok=True)
    (dossier / "config.json").write_text(json.dumps(vars(args), indent=1))
    sujets = C.charger_sujets()
    for pli in args.plis.split(","):
        entrainer_pli(args, pli, sujets, torch.device(args.device), dossier)
