"""Small SmolLM2-style causal decoder with a tied vocabulary projection."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class Block(nn.Module):
    def __init__(self, width, heads, kv_heads):
        super().__init__()
        self.heads, self.kv_heads = heads, kv_heads
        self.dim = width // heads
        hidden = 64 * math.ceil(8 * width / (3 * 64))
        self.pre_attn = nn.RMSNorm(width, eps=1e-5)
        self.qkv = nn.Linear(width, (heads + 2 * kv_heads) * self.dim, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.pre_mlp = nn.RMSNorm(width, eps=1e-5)
        self.up_gate = nn.Linear(width, hidden * 2, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x, cos, sin):
        batch, length, width = x.shape
        qkv = self.qkv(self.pre_attn(x)).view(batch, length, -1, self.dim).transpose(1, 2)
        q, k, v = qkv.split([self.heads, self.kv_heads, self.kv_heads], dim=1)
        attn = F.scaled_dot_product_attention(
            rotate(q, cos, sin), rotate(k, cos, sin), v, is_causal=True, enable_gqa=True
        )
        x = x + self.out(attn.transpose(1, 2).reshape(batch, length, width))
        up, gate = self.up_gate(self.pre_mlp(x)).chunk(2, dim=-1)
        return x + self.down(up * F.silu(gate))


class Decoder(nn.Module):
    def __init__(self, vocab, length, width=256, layers=4, heads=4, kv_heads=2):
        super().__init__()
        if width % (2 * heads) or heads % kv_heads:
            raise ValueError("Need even head dimensions and equal query groups")
        self.embedding = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(Block(width, heads, kv_heads) for _ in range(layers))
        self.norm = nn.RMSNorm(width, eps=1e-5)
        dim = width // heads
        inv = 100_000 ** (-torch.arange(0, dim, 2) / dim)
        phases = torch.outer(torch.arange(length), inv)
        self.register_buffer("cos", phases.cos())
        self.register_buffer("sin", phases.sin())
        for p in self.parameters():
            if p.ndim > 1:
                nn.init.normal_(p, std=0.02)

    def forward(self, tokens, positions=None):
        x = self.embedding(tokens)
        length = tokens.size(1)
        dtype = torch.bfloat16 if torch.is_autocast_enabled("cuda") else x.dtype
        cos, sin = self.cos[:length].to(dtype), self.sin[:length].to(dtype)
        for block in self.blocks:
            x = block(x, cos, sin)
        if positions is not None:
            x = x[:, positions]
        return F.linear(self.norm(x), self.embedding.weight)
