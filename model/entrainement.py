"""Entraînement du sélecteur + transformer + deux têtes, pli par pli, sur les vecteurs d'un CNN.

Pour chaque pli k : entraînement sur les 4 autres plis, choix du modèle sur le pli k (AUC
moyenne des deux têtes en binaire, accuracy équilibrée à 4 classes en ordinal), arrêt quand
la perte de validation ne baisse plus. Les prédictions du test sont enregistrées mais ne
sont lues que par eval.py. Perte : entropie croisée (somme des 3 « classe > j » en ordinal),
pondérée par l'inverse de l'effectif de chaque classe.
"""
import json
import math

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import config as C
from donnees import charger_features, charger_zones, cible, sujets_pli
from model.cnn import perte_cumulee
from model.evaluation import auc
from model.selection import SelecteurZones, entrees_selection
from model.tetes import ModeleComplet
from model.transformer import TransformerZones

# hyperparamètres : modèle (zones gardées, dimension, couches et têtes du transformer, dropout)
K, D, COUCHES, TETES, DROPOUT = 24, 128, 2, 4, 0.3
# et entraînement (bruit ajouté aux vecteurs du CNN, arrêt après PATIENCE époques sans progrès)
LR, WD, BATCH, EPOQUES, PATIENCE, BRUIT = 3e-4, 1e-2, 32, 300, 40, 0.1


def construire_modele(cfg):
    zones = charger_zones()[0]
    masque = torch.tensor([float(z not in cfg.exclure.split(",")) for z in zones])   # --exclure
    return ModeleComplet(SelecteurZones(cfg.selecteur == "libre"),
                         TransformerZones(len(zones), 128, D, COUCHES, TETES, K, DROPOUT),
                         D, DROPOUT, cfg.tache == "ordinal", masque)


def age_sexe(sujets, train):
    """Âge centré-réduit sur le train du pli et sexe en ±1."""
    age = (sujets["age"].to_numpy() - train["age"].mean()) / train["age"].std()
    return np.stack([age, sujets["sexe"].to_numpy() * 2.0 - 1], 1).astype(np.float32)


def score_grading(cfg, pli, sujets, feats):
    """Score de pertinence appris (--score grading) : AUC de chaque zone seule (tête par zone
    du CNN) sur le train du pli, ramenée à 0..1 (0 = hasard, 1 = meilleure zone)."""
    etat = torch.load(C.FEATURES / cfg.cnn / f"encodeur_pli{pli}.pt", map_location="cpu")
    train = sujets_pli(sujets, cfg.tache, pli)[0]
    h = feats[train["index"].to_numpy()]
    s = h @ etat["tete.weight"][0].numpy() + etat["tete.bias"].item() + etat["biais_zone"].numpy()   # N×K
    a = np.array([auc(cible(train, cfg.tache), z) for z in s.T])
    return np.clip((a - 0.5) / (a.max() - 0.5), 0, 1)


def donnees_pli(cfg, pli, sujets):
    """Entrées du modèle pour les 817 sujets : vecteurs du CNN, entrées du sélecteur, âge/sexe."""
    train = sujets_pli(sujets, cfg.tache, pli)[0]
    mesures = pd.read_csv(C.MESURES / "mesures_zones.csv").set_index("index")
    sel = entrees_selection(mesures, charger_zones()[0], cfg.tache, pli, mesures.loc[train["index"]])
    feats = charger_features(cfg.cnn, pli)
    if cfg.score == "grading":   # gardé dans runs/<nom>/ pour les prédictions
        sel[..., 0] = score_grading(cfg, pli, sujets, feats)
        np.save(C.RUNS / cfg.nom / f"grading_pli{pli}.npy", sel[0, :, 0])
    return feats, sel, age_sexe(sujets, train)


def score_validation(y, p):
    """AUC (binaire) ou accuracy équilibrée à 4 classes (ordinal, p : probabilités cumulées)."""
    return roc_auc_score(y, p) if p.ndim == 1 else balanced_accuracy_score(y, (p > 0.5).sum(1))


def entrainer_pli(args, pli, sujets, dossier):
    torch.manual_seed(args.graine + int(pli))
    np.random.seed(args.graine + int(pli))
    T = lambda a: torch.as_tensor(a, device=C.DEVICE)  # noqa: E731
    feats, sel, ages = (T(a).float() for a in donnees_pli(args, pli, sujets))
    train, val, test = sujets_pli(sujets, args.tache, pli)
    i_tr, i_va = train["index"].to_numpy(), val["index"].to_numpy()
    y = T(np.zeros(len(sujets), int))
    y[i_tr], y[i_va] = T(cible(train, args.tache)), T(cible(val, args.tache))
    effectifs = torch.bincount(y[i_tr])
    poids_classe = len(i_tr) / (len(effectifs) * effectifs)
    modele = construire_modele(args).to(C.DEVICE)
    opt = torch.optim.AdamW(modele.parameters(), lr=LR, weight_decay=WD)

    def perte(b, bruit=0):
        sans, avec = modele(feats[b] + bruit * torch.randn_like(feats[b]), sel[b], ages[b])
        cumul = lambda s: s if s.dim() == 2 else s[:, None]  # noqa: E731   (binaire : un seul seuil)
        l = perte_cumulee(cumul(sans), y[b], poids_classe) + perte_cumulee(cumul(avec), y[b], poids_classe)
        return l, sans, avec

    meilleur, attente, meilleure_perte, journal = (-1, -1), 0, float("inf"), []
    for ep in range(EPOQUES):
        modele.train()
        pertes = []
        for b in np.array_split(np.random.permutation(i_tr), math.ceil(len(i_tr) / BATCH)):
            l = perte(T(b), BRUIT)[0]
            opt.zero_grad()
            l.backward()
            torch.nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
            opt.step()
            pertes.append(l.item())
        modele.eval()
        with torch.no_grad():
            l_va, sans, avec = perte(T(i_va))
        l_va = l_va.item()
        val_sans, val_avec = (score_validation(y[i_va].cpu().numpy(), torch.sigmoid(s).cpu().numpy())
                              for s in (sans, avec))
        journal.append({"epoque": ep, "perte": np.mean(pertes), "perte_val": l_va, "val_sans": val_sans,
                        "val_avec": val_avec})
        if (val_sans + val_avec) / 2 > meilleur[0]:
            meilleur = ((val_sans + val_avec) / 2, ep)
            torch.save(modele.state_dict(), dossier / f"modele_pli{pli}.pt")
        if l_va < meilleure_perte - 1e-4:
            meilleure_perte, attente = l_va, 0
        else:
            attente += 1
            if attente >= PATIENCE:
                break
    pd.DataFrame(journal).to_csv(dossier / f"journal_pli{pli}.csv", index=False)

    modele.load_state_dict(torch.load(dossier / f"modele_pli{pli}.pt"))
    modele.eval()
    parties = {"val": (val, args.tache), "test": (test, args.tache)}
    if args.tache == "CN_AD":  # le modèle CN/AD appliqué tel quel aux MCI du test (pMCI = positif)
        parties["mci_test"] = (sujets[sujets["groupe"].isin(["sMCI", "pMCI"]) & (sujets["split"] == "test")],
                               "sMCI_pMCI")
    sortie = {}
    for nom, (df, t) in parties.items():
        with torch.no_grad():
            b = T(df["index"].to_numpy())
            sans, avec = modele(feats[b], sel[b], ages[b])
        sortie[nom] = {"index": df["index"].tolist(), "y": cible(df, t).tolist(),
                       "p_sans": torch.sigmoid(sans).tolist(), "p_avec": torch.sigmoid(avec).tolist()}
    (dossier / f"predictions_pli{pli}.json").write_text(json.dumps(sortie))
    print(f"[{args.tache} pli {pli}] gardé ep {meilleur[1]}, score val moyen des têtes {meilleur[0]:.3f}, "
          f"a = {modele.selecteur.a.item():.2f}", flush=True)


def entrainer(args):
    dossier = C.RUNS / args.nom
    dossier.mkdir(parents=True, exist_ok=True)
    (dossier / "config.json").write_text(json.dumps(vars(args), indent=1))
    for pli in C.PLIS_CV:
        entrainer_pli(args, pli, C.charger_sujets(), dossier)
