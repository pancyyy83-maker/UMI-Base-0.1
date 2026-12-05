"""A small, randomly initialized, decoder-only language model."""
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width, heads, ff):
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.project = nn.Linear(width, width, bias=False)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, ff, bias=False), nn.GELU(approximate='tanh'),
                                nn.Linear(ff, width, bias=False))

    def forward(self, x):
        batch, length, width = x.shape
        qkv = self.qkv(self.attention_norm(x)).reshape(batch, length, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.project(attended.transpose(1, 2).reshape(batch, length, width))
        return x + self.ff(self.ff_norm(x))


class LanguageModel(nn.Module):
    def __init__(self, cfg, kind='gpt'):
        super().__init__()
        if kind != 'gpt':
            raise ValueError(f'Unknown model: {kind}')
        self.cfg = dict(cfg)
        self.kind = kind
        self.token = nn.Embedding(cfg['vocab_size'], cfg['width'])
        self.position = nn.Embedding(cfg['context'], cfg['width'])
        self.blocks = nn.ModuleList(Block(cfg['width'], cfg['heads'], cfg['ff_gpt']) for _ in range(cfg['layers']))
        self.final_norm = nn.LayerNorm(cfg['width'])
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, ids):
        length = ids.size(1)
        if length > self.cfg['context']:
            raise ValueError('Context exceeds model window')
        positions = self.position(torch.arange(length, device=ids.device))
        x = self.token(ids) + positions
        for block in self.blocks:
            x = block(x)
        return F.linear(self.final_norm(x), self.token.weight)
