import torch as t
from torch.nn.functional import linear, silu


def pack(experts):
    bank = t.empty((len(experts), 3, 1408, 2048), dtype=t.bfloat16, pin_memory=True)
    for i, e in enumerate(experts):
        for j, p in enumerate(
            (e.gate_proj.weight, e.up_proj.weight, e.down_proj.weight.view(1408, 2048))
        ):
            bank[i, j].copy_(p)
    return bank


def ffn(x, w):
    return linear(silu(linear(x, w[0])) * linear(x, w[1]), w[2].view(2048, 1408))
