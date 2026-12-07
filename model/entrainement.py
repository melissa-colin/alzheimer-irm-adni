"""Entraînement du sélecteur, du transformer et des deux têtes, pli par pli, sur les vecteurs
d'un CNN. Modèle choisi sur la validation, arrêt quand la perte de validation ne baisse plus."""
import json
import math

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import config as C
from donnees import Zones, charger_features, charger_zones, cible, sujets_pli
from model.cnn import Encodeur, LR as LR_CNN, charger_encodeur, exporter, perte_cumulee
from model.evaluation import auc
from model.selection import SelecteurZones, entrees_selection
from model.tetes import ModeleComplet
from model.transformer import TransformerZones

D, COUCHES, TETES, DROPOUT = 128, 2, 4, 0.3
LR, WD, BATCH, EPOQUES, PATIENCE, BRUIT = 3e-4, 1e-2, 32, 300, 40, 0.1
LR_AJUSTE, EPOQUES_BOUT, PATIENCE_BOUT = 3e-5, 60, 15   # bout en bout : CNN entraîné avec le reste


def construire_modele(cfg):
    zones = charger_zones()[0]
    masque = torch.tensor([float(z not in cfg.exclure.split(",")) for z in zones])
    k = len(zones) if cfg.ablation == "toutes_zones" else cfg.k
    couches = 0 if cfg.ablation == "sans_transformer" else COUCHES
    return ModeleComplet(SelecteurZones(cfg.selecteur == "libre"),
                         TransformerZones(len(zones), 128, D, couches, TETES, k, DROPOUT),
                         D, DROPOUT, cfg.tache == "ordinal", masque)


def age_sexe(sujets, train):
    age = (sujets["age"].to_numpy() - train["age"].mean()) / train["age"].std()
    return np.stack([age, sujets["sexe"].to_numpy() * 2.0 - 1], 1).astype(np.float32)


def auc_zones(cfg, pli, df, feats, cnn=None):
    """AUC de chaque zone seule (tête par zone du CNN) sur les sujets df."""
    enc = charger_encodeur(cnn or cfg.cnn, pli)
    with torch.no_grad():
        s = enc.logits(torch.as_tensor(feats[df["index"].to_numpy()], device=C.DEVICE).float())
    return np.array([auc(cible(df, cfg.tache), z) for z in s.cpu().numpy().T])


def score_grading(cfg, pli, sujets, feats, cnn=None):
    """AUC de chaque zone seule sur le train du pli, ramenée à 0..1 (0 = hasard)."""
    a = auc_zones(cfg, pli, sujets_pli(sujets, cfg.tache, pli)[0], feats, cnn)
    return np.clip((a - 0.5) / (a.max() - 0.5), 0, 1)


def donnees_pli(cfg, pli, sujets):
    train = sujets_pli(sujets, cfg.tache, pli)[0]
    mesures = pd.read_csv(C.MESURES / "mesures_zones.csv").set_index("index")
    sel = entrees_selection(mesures, charger_zones()[0], cfg.tache, pli, mesures.loc[train["index"]])
    feats = None if cfg.bout_en_bout else charger_features(cfg.cnn, pli)
    if cfg.score == "grading":   # gardé pour run.py
        depart = getattr(cfg, "cnn_depart", None) if cfg.bout_en_bout else None   # bout en bout : CNN de départ
        sel[..., 0] = score_grading(cfg, pli, sujets, charger_features(depart, pli) if depart else feats, depart)
        np.save(C.RUNS / cfg.nom / f"grading_pli{pli}.npy", sel[0, :, 0])
    return feats, sel, age_sexe(sujets, train)


def vecteurs_cnn(enc, zones, modele, sel, b, augmenter):
    """Bout en bout : seules les zones gardées passent dans le CNN, les autres restent à 0."""
    with torch.no_grad():
        u = modele.poids(sel[b]).topk(modele.transformer.k, 1).indices.unique()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = enc.vecteurs(zones.cubes(b, 2 * augmenter, u.tolist()), u).float()
    f = torch.zeros(len(b), sel.shape[1], h.shape[-1], device=h.device)
    f[:, u] = h
    return f


def score_validation(y, p):
    return roc_auc_score(y, p) if p.ndim == 1 else balanced_accuracy_score(y, (p > 0.5).sum(1))


def entrainer_pli(args, pli, sujets, dossier, zones):
    torch.manual_seed(args.graine + int(pli))
    np.random.seed(args.graine + int(pli))
    T = lambda a: torch.as_tensor(a, device=C.DEVICE)  # noqa: E731
    feats, sel, ages = donnees_pli(args, pli, sujets)
    sel, ages = T(sel).float(), T(ages).float()
    train, val, test = sujets_pli(sujets, args.tache, pli)
    i_tr, i_va = train["index"].to_numpy(), val["index"].to_numpy()
    y = T(np.zeros(len(sujets), int))
    y[i_tr], y[i_va] = T(cible(train, args.tache)), T(cible(val, args.tache))
    effectifs = torch.bincount(y[i_tr])
    poids_classe = len(i_tr) / (len(effectifs) * effectifs)
    modele = construire_modele(args).to(C.DEVICE)
    modules, groupes, epoques, patience = [modele], [{"params": modele.parameters()}], EPOQUES, PATIENCE
    if args.bout_en_bout:
        enc = (charger_encodeur(args.cnn_depart, pli) if args.bout_en_bout == "ajuste"
               else Encodeur(args.tache == "ordinal").to(C.DEVICE))
        modules.append(enc)
        groupes.append({"params": enc.parameters(), "lr": LR_AJUSTE if args.bout_en_bout == "ajuste" else LR_CNN})
        epoques, patience = EPOQUES_BOUT, PATIENCE_BOUT
    else:
        feats = T(feats).float()
    opt = torch.optim.AdamW(groupes, lr=LR, weight_decay=WD)

    def vecteurs(b, augmenter=False):
        if not args.bout_en_bout:
            return feats[b] + augmenter * BRUIT * torch.randn_like(feats[b])
        # sélecteur libre, grand k ou CNN depuis zéro : beaucoup de mémoire par lot, donc des paquets plus petits pour tenir en mémoire
        paquet = 4 if args.selecteur == "libre" or args.k > 24 or args.bout_en_bout == "zero" else BATCH
        return torch.cat([vecteurs_cnn(enc, zones, modele, sel, c, augmenter) for c in b.split(paquet)])

    def perte(b, augmenter=False):
        sans, avec = modele(vecteurs(b, augmenter), sel[b], ages[b])
        cumul = lambda s: s if s.dim() == 2 else s[:, None]  # noqa: E731
        l = perte_cumulee(cumul(avec), y[b], poids_classe)
        if args.ablation != "une_tete":   # la tête « sans » oblige le modèle à tirer l'information de l'image
            l = l + perte_cumulee(cumul(sans), y[b], poids_classe)
        return l, sans, avec

    meilleur, attente, meilleure_perte, journal = (-1, -1), 0, float("inf"), []
    for ep in range(epoques):
        for m in modules:
            m.train()
        pertes = []
        for b in np.array_split(np.random.permutation(i_tr), math.ceil(len(i_tr) / BATCH)):
            l = perte(T(b), True)[0]
            opt.zero_grad()
            l.backward()
            for m in modules:
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            pertes.append(l.item())
        for m in modules:
            m.eval()
        with torch.no_grad():
            l_va, sans, avec = perte(T(i_va))
        l_va = l_va.item()
        val_sans, val_avec = (score_validation(y[i_va].cpu().numpy(), torch.sigmoid(s).cpu().numpy())
                              for s in (sans, avec))
        journal.append({"epoque": ep, "perte": np.mean(pertes), "perte_val": l_va, "val_sans": val_sans,
                        "val_avec": val_avec})
        note = val_avec if args.ablation == "une_tete" else (val_sans + val_avec) / 2
        if note > meilleur[0]:
            meilleur = (note, ep)
            torch.save(modele.state_dict(), dossier / f"modele_pli{pli}.pt")
            if args.bout_en_bout:
                torch.save(enc.state_dict(), C.FEATURES / args.cnn / f"encodeur_pli{pli}.pt")
        if args.bout_en_bout:
            print(f"[{args.tache} pli {pli}] ep {ep:3d} perte {np.mean(pertes):.3f} val {val_sans:.3f} / {val_avec:.3f}",
                  flush=True)
        if l_va < meilleure_perte - 1e-4:
            meilleure_perte, attente = l_va, 0
        else:
            attente += 1
            if attente >= patience:
                break
    pd.DataFrame(journal).to_csv(dossier / f"journal_pli{pli}.csv", index=False)
    if args.bout_en_bout:   # vecteurs du CNN retenu, pour les prédictions et l'explicabilité
        exporter(args.cnn, pli, zones)
        feats = T(charger_features(args.cnn, pli)).float()

    modele.load_state_dict(torch.load(dossier / f"modele_pli{pli}.pt"))
    modele.eval()
    parties = {"val": (val, args.tache), "test": (test, args.tache)}
    if args.tache == "CN_AD":  # le modèle CN/AD appliqué tel quel aux MCI du test (pMCI = positif)
        parties["mci_test"] = (sujets[sujets["groupe"].isin(["sMCI", "pMCI"]) & (sujets["split"] == "test")],
                               "sMCI_pMCI")
    enc = charger_encodeur(args.cnn, pli)   # pour comparer au CNN seul
    sortie = {}
    for nom, (df, t) in parties.items():
        with torch.no_grad():
            b = T(df["index"].to_numpy())
            sans, avec = modele(feats[b], sel[b], ages[b])
            cnn = enc.proba(enc.logits(feats[b]))
        sortie[nom] = {"index": df["index"].tolist(), "y": cible(df, t).tolist(),
                       "p_sans": torch.sigmoid(sans).tolist(), "p_avec": torch.sigmoid(avec).tolist()}
        if not args.bout_en_bout:   # en bout en bout, les têtes par zone du CNN ne sont plus entraînées
            sortie[nom]["p_cnn"] = cnn.tolist()
    (dossier / f"predictions_pli{pli}.json").write_text(json.dumps(sortie))
    print(f"[{args.tache} pli {pli}] gardé ep {meilleur[1]}, score val moyen des têtes {meilleur[0]:.3f}, "
          f"a = {modele.selecteur.a.item():.2f}", flush=True)


def entrainer(args):
    dossier = C.RUNS / args.nom
    dossier.mkdir(parents=True, exist_ok=True)
    zones = None
    if args.bout_en_bout:   # le CNN entraîné avec le reste est rangé sous le nom du run
        args.cnn_depart, args.cnn = args.cnn, args.nom
        (C.FEATURES / args.cnn).mkdir(parents=True, exist_ok=True)
        volumes = torch.from_numpy(np.load(C.PREPROCESSED / "volumes.npy")).to(C.DEVICE)
        zones = Zones(volumes)
    (dossier / "config.json").write_text(json.dumps(vars(args), indent=1))
    for pli in C.PLIS_CV:
        entrainer_pli(args, pli, C.charger_sujets(), dossier, zones)
