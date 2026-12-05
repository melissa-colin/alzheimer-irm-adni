"""Transformer entre les k zones gardées : un token par zone (vecteur du CNN × poids + embedding de zone) et un CLS."""
import torch
import torch.nn as nn


class TransformerZones(nn.Module):
    def __init__(self, n_zones, dim_cnn, d, couches, tetes, k, dropout):
        super().__init__()
        self.k = k
        self.proj = nn.Sequential(nn.LayerNorm(dim_cnn), nn.Linear(dim_cnn, d))
        self.emb_zone = nn.Embedding(n_zones, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.emb_zone.weight, std=0.02)
        # une couche à la fois : nn.TransformerEncoder copierait la même initialisation
        self.couches = nn.ModuleList([
            nn.TransformerEncoderLayer(d, tetes, 4 * d, dropout, activation="gelu", batch_first=True, norm_first=True)
            for _ in range(couches)])
        self.norme = nn.LayerNorm(d)

    def tokens(self, feats, poids):
        garder = poids.topk(self.k, dim=1).indices
        f = torch.gather(feats, 1, garder[..., None].expand(-1, -1, feats.shape[-1]))
        w = torch.gather(poids, 1, garder)[..., None]
        x = torch.cat([self.cls.expand(len(f), -1, -1), self.proj(f) * w + self.emb_zone(garder)], 1)
        return x, garder

    def forward(self, feats, poids):
        x, _ = self.tokens(feats, poids)
        if not self.couches:   # ablation sans transformer : moyenne des tokens
            return self.norme(x[:, 1:].mean(1))
        for couche in self.couches:
            x = couche(x)
        return self.norme(x[:, 0])
