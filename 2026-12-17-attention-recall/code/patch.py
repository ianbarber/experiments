"""Explicit causal grouped-query attention with a post-softmax intervention."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from model import rotate


@dataclass
class Trace:
    logits: torch.Tensor
    probabilities: list[torch.Tensor]
    outputs: list[torch.Tensor]


def read(row, value, donor, layers, site, depth):
    """The value matrix always comes from this forward pass.

    'output' is the separate plumbing check and bypasses the final read entirely.
    """
    if donor is None or depth not in layers:
        return row, row @ value
    if site == "output":
        x = row @ value
        x[:, :, -1] = donor.outputs[depth][:, :, -1]
        return row, x
    if site == "last":
        row[:, :, -1] = donor.probabilities[depth][:, :, -1]
    elif site == "all":
        row = donor.probabilities[depth]
    else:
        raise ValueError(site)
    return row, row @ value


@torch.inference_mode()
def forward(model, tokens, donor=None, layers=None, site="last"):
    """Inputs in a batch have one common length. No padding or position remapping."""
    batch, length = tokens.shape
    x = model.embedding(tokens)
    if layers is None:
        layers = range(len(model.blocks))
    cos, sin = model.cos[:length], model.sin[:length]
    future = torch.ones((length, length), dtype=torch.bool, device=x.device).triu(1)
    probabilities, outputs = [], []
    for depth, block in enumerate(model.blocks):
        qkv = block.qkv(block.pre_attn(x)).view(batch, length, -1, block.dim).transpose(1, 2)
        q, k, v = qkv.split([block.heads, block.kv_heads, block.kv_heads], dim=1)
        copies = block.heads // block.kv_heads
        q = rotate(q, cos, sin)
        k = rotate(k, cos, sin).repeat_interleave(copies, dim=1)
        v = v.repeat_interleave(copies, dim=1)
        scores = (q @ k.transpose(-1, -2)) * (block.dim**-0.5)
        row = scores.masked_fill(future, -torch.inf).softmax(-1)
        row, output = read(row, v, donor, layers, site, depth)
        probabilities.append(row)
        outputs.append(output)
        x = x + block.out(output.transpose(1, 2).reshape(batch, length, -1))
        up, gate = block.up_gate(block.pre_mlp(x)).chunk(2, dim=-1)
        x = x + block.down(up * F.silu(gate))
    logits = F.linear(model.norm(x[:, -1]), model.embedding.weight)
    return Trace(logits, probabilities, outputs)


def select(trace, index):
    """Subset clean maps for matched donor pairs. The intervention never reads donor logits."""
    return Trace(
        trace.logits[index],
        [r[index] for r in trace.probabilities],
        [x[index] for x in trace.outputs],
    )
