"""Entraîner le modèle final sur les 5 folds puis l'évaluer sur le test.

    python train.py CN_AD         # ou : python train.py ordinal ; une autre seed : python train.py CN_AD 1

1. CNN des zones pré-entraîné seul (fait une fois par tâche, seed 42) -> runs/<tâche>/cnn_pli*.pt
2. sélecteur, transformer et têtes entraînés avec le CNN -> runs/<tâche>/graine<seed>/
"""
import json
import math
import sys

import numpy as np
import torch
from scipy.stats import bootstrap
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix, roc_auc_score

import config as C
from donnees import Zones, cible, mesures_tous, sujets_pli
from modele import Encodeur, Modele, age_sexe, encoder_tous, entrees_selection, perte_cumulee

LR, WD, BATCH, EPOQUES, PATIENCE = 3e-4, 1e-2, 32, 60, 15
LR_CNN_SEUL, LR_CNN, BATCH_CNN = 3e-4, 3e-5, 4


def T(a):
    return torch.as_tensor(np.asarray(a), device=C.DEVICE)


def score_val(y, p):
    """AUC en CN/AD, BA4 en ordinal."""
    if p.ndim == 1:
        return roc_auc_score(y, p)
    return balanced_accuracy_score(y, (p > 0.5).sum(1))


def poids_classes(y):
    n = torch.bincount(y)
    return len(y) / (len(n) * n)


def pre_entrainer_cnn(tache, pli, sujets, zones, chemin):
    torch.manual_seed(42 + int(pli))
    np.random.seed(42 + int(pli))
    train, val, _ = sujets_pli(sujets, tache, pli)
    i_tr, i_va = train["index"].to_numpy(), val["index"].to_numpy()
    y = T(np.zeros(len(sujets), int))
    y[i_tr] = T(cible(train, tache))
    w = poids_classes(y[i_tr])
    enc = Encodeur(tache == "ordinal").to(C.DEVICE)
    opt = torch.optim.AdamW(enc.parameters(), lr=LR_CNN_SEUL, weight_decay=1e-4)
    lots = math.ceil(len(i_tr) / BATCH_CNN)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR_CNN_SEUL, total_steps=EPOQUES * lots, pct_start=0.05)
    meilleur, attente = -1, 0
    for ep in range(EPOQUES):
        enc.train()
        for b in np.array_split(np.random.permutation(i_tr), lots):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, lg = enc(zones.cubes(b, decalage=2))
            seuils = enc.seuils() if enc.seuils is not None else 0
            perte = perte_cumulee(lg.float()[..., None] - seuils, y[b][:, None].expand_as(lg), w)
            opt.zero_grad()
            perte.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            opt.step()
            sched.step()
        with torch.no_grad():
            p = enc.proba(enc.tete(encoder_tous(enc, zones, i_va)).squeeze(-1) + enc.biais_zone).cpu().numpy()
        yv = cible(val, tache)
        a = roc_auc_score(yv, p) if p.ndim == 1 else np.mean([roc_auc_score(yv[np.isin(yv, c)] == c[1], p.sum(1)[np.isin(yv, c)])
                                                              for c in ([0, 3], [1, 2])])
        print(f"[CNN {tache} fold {pli}] epoch {ep} AUC val {a:.3f}", flush=True)
        if a > meilleur:
            meilleur, attente = a, 0
            torch.save(enc.state_dict(), chemin)
        else:
            attente += 1
            if attente >= PATIENCE:
                break


def entrainer(tache, pli, sujets, zones, mesures, graine, dossier):
    torch.manual_seed(graine + int(pli))
    np.random.seed(graine + int(pli))
    train, val, test = sujets_pli(sujets, tache, pli)
    sel = T(entrees_selection(mesures, tache, pli, mesures.loc[train["index"]]))
    ages = T(age_sexe(sujets, train))
    i_tr, i_va = train["index"].to_numpy(), val["index"].to_numpy()
    y = T(np.zeros(len(sujets), int))
    y[i_tr], y[i_va] = T(cible(train, tache)), T(cible(val, tache))
    w = poids_classes(y[i_tr])
    modele = Modele(tache).to(C.DEVICE)
    enc = Encodeur(tache == "ordinal").to(C.DEVICE)
    enc.load_state_dict(torch.load(C.RUNS / tache / f"cnn_pli{pli}.pt", map_location=C.DEVICE))
    opt = torch.optim.AdamW([{"params": modele.parameters()}, {"params": enc.parameters(), "lr": LR_CNN}],
                            lr=LR, weight_decay=WD)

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
        f = torch.cat([vecteurs(c, augmenter) for c in b.split(BATCH)])
        sans, avec = modele(f, sel[b], ages[b])
        cumul = (lambda s: s) if tache == "ordinal" else (lambda s: s[:, None])
        return perte_cumulee(cumul(sans), y[b], w) + perte_cumulee(cumul(avec), y[b], w), avec

    meilleur, meilleure_perte, attente = -1, float("inf"), 0
    for ep in range(EPOQUES):
        modele.train()
        enc.train()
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
        note = score_val(y[i_va].cpu().numpy(), torch.sigmoid(avec).cpu().numpy())   # epoch choisie sur la tête « avec »
        print(f"[{tache} fold {pli}] epoch {ep} loss val {l_va.item():.3f} score val {note:.3f}", flush=True)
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
    return cible(test, tache), torch.sigmoid(sans).cpu().numpy(), torch.sigmoid(avec).cpu().numpy()


def metriques(tache, y, p):
    if tache == "CN_AD":
        pred = p >= 0.5
        return {"BA": balanced_accuracy_score(y, pred), "AUC": roc_auc_score(y, p),
                "sensibilité": pred[y == 1].mean(), "spécificité": 1 - pred[y == 0].mean()}
    pred, mci = (p > 0.5).sum(1), np.isin(y, [1, 2])
    return {"BA4": balanced_accuracy_score(y, pred), "kappa": cohen_kappa_score(y, pred, weights="quadratic"),
            "à un stade près": np.mean(np.abs(pred - y) <= 1),
            "BA sMCI/pMCI": balanced_accuracy_score(y[mci] == 2, pred[mci] >= 2),
            "AUC sMCI/pMCI": roc_auc_score(y[mci] == 2, p[mci].sum(1))}


def evaluer(tache, y, probas, dossier):
    lignes = [f"# Test, {tache} (moyenne des 5 folds, IC à 95 % par bootstrap)", ""]
    for tete, p in probas.items():
        m = metriques(tache, y, p)
        ic = {k: bootstrap((np.arange(len(y)),), lambda i: metriques(tache, y[i], p[i])[k], vectorized=False,
                           n_resamples=2000, method="percentile", random_state=0).confidence_interval for k in m}
        lignes.append(f"- tête {tete} : " + ", ".join(f"{k} {v:.3f} [{ic[k].low:.3f} ; {ic[k].high:.3f}]"
                                                    for k, v in m.items()))
    if tache == "ordinal":
        lignes += ["", "Matrice de confusion (tête avec ; lignes = vrai, colonnes = prédit, CN sMCI pMCI AD) :",
                   str(confusion_matrix(y, (probas["avec"] > 0.5).sum(1)))]
    (dossier / "resultats.md").write_text("\n".join(lignes) + "\n")
    print("\n".join(lignes))


def main():
    tache = sys.argv[1]
    graine = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    dossier = C.dossier_run(tache, graine)
    dossier.mkdir(parents=True, exist_ok=True)
    sujets = C.charger_sujets()
    volumes = np.load(C.PREPROCESSED / "volumes.npy")
    mesures = mesures_tous(volumes).set_index(sujets["index"])
    zones = Zones(torch.from_numpy(volumes).to(C.DEVICE))
    sorties = []
    for pli in C.PLIS:
        cnn = C.RUNS / tache / f"cnn_pli{pli}.pt"
        if not cnn.exists():
            pre_entrainer_cnn(tache, pli, sujets, zones, cnn)
        sorties.append(entrainer(tache, pli, sujets, zones, mesures, graine, dossier))
    y = sorties[0][0]
    probas = {"sans": np.mean([s[1] for s in sorties], 0), "avec": np.mean([s[2] for s in sorties], 0)}
    np.savez(dossier / "predictions_test.npz", y=y, **probas)
    evaluer(tache, y, probas, dossier)


if __name__ == "__main__":
    main()
