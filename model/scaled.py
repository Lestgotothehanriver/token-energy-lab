import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

V = 12288


class Block(nn.Module):
    def __init__(self,D):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3 * D)
        self.out = nn.Linear(D, D)
        self.ff = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 4 * D),
                                nn.GELU(), nn.Linear(4 * D, D))

    def forward(self, x):
        b, length, _ = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, length, 3, self.norm.normalized_shape[0]//64, 64).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape(b, length, x.size(-1)))
        return x + self.ff(x)


class Decoder(nn.Module):
    def __init__(self,D,depth):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.pos = nn.Parameter(torch.randn(1024, D) * .02)
        self.layers = nn.ModuleList(Block(D) for _ in range(depth))
        self.norm = nn.LayerNorm(D)
        nn.init.normal_(self.emb.weight, std=.02)

    def forward(self, tokens, mode):
        x = self.emb(tokens) + self.pos[:tokens.size(1)]
        for i, layer in enumerate(self.layers):
            if mode == 'all' or (mode == 'half' and i % 2 == 0):
                x = checkpoint(layer, x, use_reentrant=False, preserve_rng_state=False)
            else:
                x = layer(x)
        return F.linear(self.norm(x), self.emb.weight)

