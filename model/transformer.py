"""Le transformer entre les zones, sur les vecteurs du CNN.

Pour chaque patient :
1. on garde les k zones de plus fort poids (sélecteur) ;
2. chaque zone devient un token : vecteur du CNN projeté en dimension d, multiplié par son
   poids, plus un embedding qui dit de quelle zone il s'agit ;
3. un token CLS et quelques couches de self-attention (pré-normalisées, celles de PyTorch)
   font dialoguer les zones ; la sortie du CLS résume le cerveau.
"""
import torch
import torch.nn as nn


class TransformerZones(nn.Module):
    def __init__(self, n_zones, dim_cnn=128, d=128, couches=2, tetes=4, k=24, dropout=0.2):
        super().__init__()
        self.k = k
        self.proj = nn.Sequential(nn.LayerNorm(dim_cnn), nn.Linear(dim_cnn, d))
        self.emb_zone = nn.Embedding(n_zones, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.emb_zone.weight, std=0.02)
        # couches créées une par une (nn.TransformerEncoder copierait la même initialisation)
        self.couches = nn.ModuleList([
            nn.TransformerEncoderLayer(d, tetes, 4 * d, dropout, activation="gelu", batch_first=True, norm_first=True)
            for _ in range(couches)])
        self.norme = nn.LayerNorm(d)

    def tokens(self, feats, poids):
        """Tokens d'entrée (CLS + k zones gardées) et indices des zones gardées."""
        garder = poids.topk(min(self.k, feats.shape[1]), dim=1).indices      # B×k
        f = torch.gather(feats, 1, garder[..., None].expand(-1, -1, feats.shape[-1]))
        w = torch.gather(poids, 1, garder)[..., None]
        x = torch.cat([self.cls.expand(len(f), -1, -1), self.proj(f) * w + self.emb_zone(garder)], 1)
        return x, garder

    def forward(self, feats, poids):
        """feats : B×K×dim_cnn (vecteurs du CNN), poids : B×K (sélecteur) -> résumé B×d."""
        x, _ = self.tokens(feats, poids)
        for couche in self.couches:
            x = couche(x)
        return self.norme(x[:, 0])
