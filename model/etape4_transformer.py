"""Étape 4 : un transformer entre les zones, sur les vecteurs du CNN pré-entraîné (étape 3).

Pour chaque patient :
1. on garde les k zones de plus fort poids (sélecteur de l'étape 3) ;
2. chaque zone devient un token : vecteur du CNN projeté en dimension d, multiplié par son
   poids, plus un embedding qui dit de quelle zone il s'agit ;
3. un token CLS et quelques couches de self-attention (pré-normalisées) font dialoguer les
   zones ; la sortie du CLS résume le cerveau.
L'attention du CLS vers les zones et les zones retenues sont gardées pour l'explicabilité.
"""
import torch
import torch.nn as nn


class Bloc(nn.Module):
    def __init__(self, d, tetes, dropout):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, tetes, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)
        self.attention = None

    def forward(self, x):
        h = self.n1(x)
        h, w = self.attn(h, h, h, need_weights=True, average_attn_weights=True)
        self.attention = w.detach()
        x = x + self.drop(h)
        return x + self.drop(self.mlp(self.n2(x)))


class TransformerZones(nn.Module):
    def __init__(self, n_zones, dim_cnn=128, d=128, couches=2, tetes=4, k=24, dropout=0.2):
        super().__init__()
        self.k = k
        self.proj = nn.Sequential(nn.LayerNorm(dim_cnn), nn.Linear(dim_cnn, d))
        self.emb_zone = nn.Embedding(n_zones, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.emb_zone.weight, std=0.02)
        self.blocs = nn.ModuleList([Bloc(d, tetes, dropout) for _ in range(couches)])
        self.norme = nn.LayerNorm(d)
        self.zones_gardees = None

    def forward(self, feats, poids):
        """feats : B×K×dim_cnn (vecteurs du CNN), poids : B×K (sélecteur) -> résumé B×d."""
        k = min(self.k, feats.shape[1])
        garder = poids.topk(k, dim=1).indices                      # B×k
        self.zones_gardees = garder.detach()
        f = torch.gather(feats, 1, garder[..., None].expand(-1, -1, feats.shape[-1]))
        w = torch.gather(poids, 1, garder)[..., None]
        tokens = self.proj(f) * w + self.emb_zone(garder)
        x = torch.cat([self.cls.expand(len(tokens), -1, -1), tokens], 1)
        for bloc in self.blocs:
            x = bloc(x)
        return self.norme(x[:, 0])

    def attention_cls(self):
        """Attention du CLS vers les zones retenues, dernière couche : B×k."""
        return self.blocs[-1].attention[:, 0, 1:]
