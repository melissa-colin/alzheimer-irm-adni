"""Entraîner le modèle final sur les 5 folds puis l'évaluer sur le test.

    python train.py                          # réglages du rapport, seed 42 -> runs/graine42/
    python train.py --graine 1               # une autre seed
    python train.py --k 8 --dropout 0.1 --lr 1e-4 --nom essai_k8   # autres réglages -> runs/essai_k8/
    python train.py --cnn chemin/vers/dossier   # partir d'un CNN déjà pré-entraîné (cnn_pli0.pt ... cnn_pli4.pt)
    python train.py --variante sans_transformer --nom sans_transformer_graine42   # une ligne de l'ablation
    python train.py --exclure hippocampus_G,amygdala_G --nom sans_consensus   # test fort : zones jamais gardées

1. CNN des zones pré-entraîné seul (fait une fois, seed 42) -> runs/cnn_pli*.pt
   (sauté si les fichiers existent déjà ; les supprimer pour le refaire)
2. sélecteur, transformer et têtes entraînés avec le CNN -> runs/<nom>/
L'ablation cn_ad n'entraîne que sur CN et AD (un seul seuil, son propre CNN dans runs/cnn_cn_ad/).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import bootstrap
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix, roc_auc_score

import config as C
from donnees import Zones, cible, mesures_tous, sujets_pli
from modele import Encodeur, Modele, age_sexe, cumul_softmax, encoder_tous, entrees_selection, perte_cumulee

LR, WD, BATCH, EPOQUES, PATIENCE = 3e-4, 1e-2, 32, 60, 15
LR_CNN_SEUL, LR_CNN, BATCH_CNN = 3e-4, 3e-5, 4


def T(a):
    return torch.as_tensor(np.asarray(a), device=C.DEVICE)


def auc_paires(y, s, classes):
    """Moyenne des AUC CN/AD et sMCI/pMCI du score s (les paires présentes dans `classes`)."""
    paires = [[classes.index(a), classes.index(b)] for a, b in C.TACHES.values() if a in classes and b in classes]
    return np.mean([roc_auc_score(y[np.isin(y, c)] == c[1], s[np.isin(y, c)]) for c in paires])


def poids_classes(y):
    n = torch.bincount(y)
    return len(y) / (len(n) * n)


def pre_entrainer_cnn(pli, sujets, zones, chemin, classes):
    torch.manual_seed(42 + int(pli))
    np.random.seed(42 + int(pli))
    train, val, _ = sujets_pli(sujets, pli, classes)
    i_tr, i_va = train["index"].to_numpy(), val["index"].to_numpy()
    y = T(np.zeros(len(sujets), int))
    y[i_tr] = T(cible(train, classes))
    w = poids_classes(y[i_tr])
    enc = Encodeur(len(classes) - 1).to(C.DEVICE)
    opt = torch.optim.AdamW(enc.parameters(), lr=LR_CNN_SEUL, weight_decay=1e-4)
    lots = math.ceil(len(i_tr) / BATCH_CNN)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR_CNN_SEUL, total_steps=EPOQUES * lots, pct_start=0.05)
    meilleur, attente = -1, 0
    for ep in range(EPOQUES):
        enc.train()
        for b in np.array_split(np.random.permutation(i_tr), lots):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, lg = enc(zones.cubes(b, decalage=2))
            perte = perte_cumulee(lg.float()[..., None] - enc.seuils(), y[b][:, None].expand_as(lg), w)
            opt.zero_grad()
            perte.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            opt.step()
            sched.step()
        with torch.no_grad():
            p = enc.proba(enc.tete(encoder_tous(enc, zones, i_va)).squeeze(-1) + enc.biais_zone).cpu().numpy()
        a = auc_paires(cible(val, classes), p.sum(1), classes)
        print(f"[CNN fold {pli}] epoch {ep} AUC val {a:.3f}", flush=True)
        if a > meilleur:
            meilleur, attente = a, 0
            torch.save(enc.state_dict(), chemin)
        else:
            attente += 1
            if attente >= PATIENCE:
                break


def score_grading(enc, zones, train):
    """Ablation « grading » : AUC de chaque zone seule (tête par zone du CNN de départ) sur le train du fold,
    moyenne des AUC CN/AD et sMCI/pMCI, ramenée à 0..1 (0 = hasard)."""
    with torch.no_grad():
        s = (enc.tete(encoder_tous(enc, zones, train["index"].to_numpy())).squeeze(-1) + enc.biais_zone).cpu().numpy()
    a = np.array([auc_paires(cible(train), z, C.CLASSES) for z in s.T])
    return np.clip((a - 0.5) / (a.max() - 0.5), 0, 1)


def entrainer(pli, sujets, zones, mesures, graine, dossier, dossier_cnn, k, dropout, variante="", exclure=()):
    torch.manual_seed(graine + int(pli))
    np.random.seed(graine + int(pli))
    classes = ["CN", "AD"] if variante == "cn_ad" else C.CLASSES
    train, val, _ = sujets_pli(sujets, pli, classes)
    test = sujets_pli(sujets, pli)[2]   # toujours évalué sur les quatre stades
    sel = T(entrees_selection(mesures, pli, mesures.loc[train["index"]]))
    ages = T(age_sexe(sujets, train))
    i_tr, i_va = train["index"].to_numpy(), val["index"].to_numpy()
    y = T(np.zeros(len(sujets), int))
    y[i_tr], y[i_va] = T(cible(train, classes)), T(cible(val, classes))
    w = poids_classes(y[i_tr])
    modele = Modele(k, dropout, variante, exclure, len(classes) - 1).to(C.DEVICE)
    enc = Encodeur(len(classes) - 1).to(C.DEVICE)
    if variante != "zero":   # zero : CNN appris depuis zéro avec le reste, sans pré-entraînement
        enc.load_state_dict(torch.load(dossier_cnn / f"cnn_pli{pli}.pt", map_location=C.DEVICE))
    if variante == "grading":
        sel[..., 0] = T(score_grading(enc, zones, train)).float()
    groupes = [{"params": modele.parameters()}]
    if variante == "cnn_gele":   # CNN gardé tel qu'après son entraînement seul
        enc.requires_grad_(False)
    else:
        groupes.append({"params": enc.parameters(), "lr": LR_CNN_SEUL if variante == "zero" else LR_CNN})
    opt = torch.optim.AdamW(groupes, lr=LR, weight_decay=WD)
    # beaucoup de zones différentes par lot : le CNN passe par paquets de 4 patients pour tenir en mémoire
    paquet = 4 if variante in ("libre", "zero") or modele.transformer.k > 24 else BATCH

    def vecteurs(b, augmenter):
        """Seules les zones gardées passent dans le CNN, les autres restent à 0."""
        with torch.no_grad():
            u = modele.poids(sel[b]).topk(modele.transformer.k, 1).indices.unique()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = enc.vecteurs(zones.cubes(b, 2 * augmenter, u.tolist()), u).float()
        f = torch.zeros(len(b), sel.shape[1], h.shape[-1], device=h.device)
        f[:, u] = h
        return f

    def perte(b, augmenter=False):
        f = torch.cat([vecteurs(c, augmenter) for c in b.split(paquet)])
        sans, avec = modele(f, sel[b], ages[b])
        if variante == "softmax":
            l = F.cross_entropy(avec, y[b], weight=w) + F.cross_entropy(sans, y[b], weight=w)
            return l, cumul_softmax(avec)
        l = perte_cumulee(avec, y[b], w)
        if variante != "une_tete":
            l = l + perte_cumulee(sans, y[b], w)
        return l, avec

    meilleur, meilleure_perte, attente = -1, float("inf"), 0
    for ep in range(EPOQUES):
        modele.train()
        enc.train(variante != "cnn_gele")
        for b in np.array_split(np.random.permutation(i_tr), math.ceil(len(i_tr) / BATCH)):
            l = perte(T(b), True)[0]
            opt.zero_grad()
            l.backward()
            torch.nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            opt.step()
        modele.eval()
        enc.eval()
        with torch.no_grad():
            l_va, avec = perte(T(i_va))
        # epoch choisie sur la BA de la tête « avec » (BA4 pour le modèle final)
        note = balanced_accuracy_score(y[i_va].cpu().numpy(), (avec > 0).sum(1).cpu().numpy())
        print(f"[fold {pli}] epoch {ep} loss val {l_va.item():.3f} score val {note:.3f}", flush=True)
        if note > meilleur:
            meilleur = note
            torch.save(modele.state_dict(), dossier / f"modele_pli{pli}.pt")
            torch.save(enc.state_dict(), dossier / f"cnn_pli{pli}.pt")
        if l_va.item() < meilleure_perte - 1e-4:   # arrêt quand la loss de validation ne baisse plus
            meilleure_perte, attente = l_va.item(), 0
        else:
            attente += 1
            if attente >= PATIENCE:
                break

    modele.load_state_dict(torch.load(dossier / f"modele_pli{pli}.pt"))
    enc.load_state_dict(torch.load(dossier / f"cnn_pli{pli}.pt"))
    modele.eval()
    with torch.no_grad():
        b = test["index"].to_numpy()
        sans, avec = modele(encoder_tous(enc, zones, b), sel[b], ages[b])
        if variante == "softmax":
            sans, avec = cumul_softmax(sans), cumul_softmax(avec)
    return cible(test), torch.sigmoid(sans).cpu().numpy(), torch.sigmoid(avec).cpu().numpy()


def metriques(y, p):
    """y : les quatre stades. Score s = somme des P(classe > j) ; un patient est compté malade (AD, ou pMCI chez
    les MCI) si le stade prédit est pMCI ou AD (ou AD pour l'ablation cn_ad, à un seul seuil)."""
    s, pred = p.sum(1), (p > 0.5).sum(1)
    malade, cnad, mci = pred >= (p.shape[1] + 1) // 2, np.isin(y, [0, 3]), np.isin(y, [1, 2])
    m = {"BA CN/AD": balanced_accuracy_score(y[cnad] == 3, malade[cnad]), "AUC CN/AD": roc_auc_score(y[cnad] == 3, s[cnad]),
         "BA sMCI/pMCI": balanced_accuracy_score(y[mci] == 2, malade[mci]),
         "AUC sMCI/pMCI": roc_auc_score(y[mci] == 2, s[mci]),
         "sensibilité sMCI/pMCI": malade[y == 2].mean(), "spécificité sMCI/pMCI": 1 - malade[y == 1].mean()}
    if p.shape[1] == 3:
        m.update({"BA4": balanced_accuracy_score(y, pred), "kappa": cohen_kappa_score(y, pred, weights="quadratic"),
                  "à un stade près": np.mean(np.abs(pred - y) <= 1)})
    return m


def evaluer(y, probas, dossier):
    lignes = ["# Test (moyenne des 5 folds, IC à 95 % par bootstrap)", ""]
    for tete, p in probas.items():
        m = metriques(y, p)
        ic = {k: bootstrap((np.arange(len(y)),), lambda i: metriques(y[i], p[i])[k], vectorized=False,
                           n_resamples=2000, method="percentile", random_state=0).confidence_interval for k in m}
        lignes.append(f"- tête {tete} : " + ", ".join(f"{k} {v:.3f} [{ic[k].low:.3f} ; {ic[k].high:.3f}]"
                                                    for k, v in m.items()))
    if probas["avec"].shape[1] == 3:
        lignes += ["", "Matrice de confusion (tête avec ; lignes = vrai, colonnes = prédit, CN sMCI pMCI AD) :",
                   str(confusion_matrix(y, (probas["avec"] > 0.5).sum(1)))]
    (dossier / "resultats.md").write_text("\n".join(lignes) + "\n")
    print("\n".join(lignes))


def main():
    global LR, LR_CNN, EPOQUES
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graine", type=int, default=42)
    p.add_argument("--k", type=int, default=C.K, help="zones gardées par patient")
    p.add_argument("--dropout", type=float, default=C.DROPOUT)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--lr-cnn", type=float, default=LR_CNN)
    p.add_argument("--epoques", type=int, default=EPOQUES)
    p.add_argument("--cnn", type=Path, help="dossier des cnn_pli*.pt pré-entraînés (défaut : runs/)")
    p.add_argument("--nom", help="dossier de sortie dans runs/ (défaut : graine<seed>)")
    p.add_argument("--variante", default="", choices=["", "sans_transformer", "une_tete", "libre", "grading",
                                                       "cnn_gele", "zero", "softmax", "fixe", "sans_litterature", "cn_ad"],
                   help="une ligne de l'ablation")
    p.add_argument("--exclure", default="", help="zones jamais gardées, séparées par des virgules (test fort)")
    args = p.parse_args()
    graine, k, dropout = args.graine, args.k, args.dropout
    exclure = [z for z in args.exclure.split(",") if z]
    LR, LR_CNN, EPOQUES = args.lr, args.lr_cnn, args.epoques
    dossier = C.dossier_run(args.nom or f"graine{graine}")
    dossier.mkdir(parents=True, exist_ok=True)
    (dossier / "reglages.json").write_text(json.dumps({"graine": graine, "k": k, "dropout": dropout, "lr": LR,
                                                       "lr_cnn": LR_CNN, "epoques": EPOQUES,
                                                       "cnn": str(args.cnn or C.RUNS),
                                                       "variante": args.variante, "exclure": exclure}, indent=1))
    sujets = C.charger_sujets()
    volumes = np.load(C.PREPROCESSED / "volumes.npy")
    mesures = mesures_tous(volumes).set_index(sujets["index"])
    zones = Zones(torch.from_numpy(volumes).to(C.DEVICE))
    sorties = []
    cn_ad = args.variante == "cn_ad"
    dossier_cnn = args.cnn or (C.RUNS / "cnn_cn_ad" if cn_ad else C.RUNS)
    for pli in C.PLIS:
        cnn = dossier_cnn / f"cnn_pli{pli}.pt"
        if not cnn.exists() and args.variante != "zero":
            dossier_cnn.mkdir(parents=True, exist_ok=True)
            pre_entrainer_cnn(pli, sujets, zones, cnn, ["CN", "AD"] if cn_ad else C.CLASSES)
        sorties.append(entrainer(pli, sujets, zones, mesures, graine, dossier, dossier_cnn, k, dropout,
                                 args.variante, exclure))
    y = sorties[0][0]
    probas = {"sans": np.mean([s[1] for s in sorties], 0), "avec": np.mean([s[2] for s in sorties], 0)}
    np.savez(dossier / "predictions_test.npz", y=y, **probas)
    evaluer(y, probas, dossier)


if __name__ == "__main__":
    main()
