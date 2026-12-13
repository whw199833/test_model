"""Models for the financial time-series example, without Megatron dependencies.

``TSMlpModel`` mirrors ``examples/financial_timeseries/ts_mlp_model.py`` (Megatron-LM fd8330e)
layer-for-layer, but subclasses ``nn.Module`` instead of ``MegatronModule`` so it runs on a single
GPU on Windows (no NCCL / megatron.core). ``TSCausalTransformer`` is the "real architecture" the
example leaves as a TODO: same inputs/outputs, but each position attends causally over the context.

Tensor contract (same as the Megatron example):
    patches   (B, L, P, F) float
    inst_id   (B,)         int
    patch_tod (B, L)       int
    -> {"return": (B, L, H), "volshare": (B, L, H)}
"""

from __future__ import annotations

import torch
import torch.nn as nn


class _Embed(nn.Module):
    """patch MLP-in + instrument embedding + time-of-day embedding (shared by both models)."""

    def __init__(self, hidden: int, n_instruments: int, n_features: int, patch_len: int, n_tod: int):
        super().__init__()
        self.patch_embed = nn.Linear(patch_len * n_features, hidden)
        self.inst_embed = nn.Embedding(n_instruments, hidden)
        self.tod_embed = nn.Embedding(n_tod, hidden)

    def forward(self, patches, inst_id, patch_tod):
        B, L, P, F = patches.shape
        x = patches.reshape(B, L, P * F).to(self.patch_embed.weight.dtype)
        h = self.patch_embed(x) + self.inst_embed(inst_id).unsqueeze(1)
        return h + self.tod_embed(patch_tod.clamp_max(self.tod_embed.num_embeddings - 1))


class TSMlpModel(nn.Module):
    """Per-patch MLP, no attention: the Megatron example's placeholder model."""

    def __init__(self, *, hidden: int, num_layers: int, n_instruments: int, n_features: int,
                 patch_len: int, context_len: int, n_horizons: int, n_tod: int, **_):
        super().__init__()
        self.embed = _Embed(hidden, n_instruments, n_features, patch_len, n_tod)
        body = []
        for _ in range(max(1, num_layers)):
            body += [nn.Linear(hidden, hidden), nn.GELU()]
        self.body = nn.Sequential(*body)
        self.head_return = nn.Linear(hidden, n_horizons)
        self.head_volshare = nn.Linear(hidden, n_horizons)

    def forward(self, patches, inst_id, patch_tod):
        h = self.body(self.embed(patches, inst_id, patch_tod))
        return {"return": self.head_return(h), "volshare": self.head_volshare(h)}


class TSCausalTransformer(nn.Module):
    """Pre-LN causal transformer over the L patch tokens (learned absolute positions)."""

    def __init__(self, *, hidden: int, num_layers: int, num_heads: int, n_instruments: int,
                 n_features: int, patch_len: int, context_len: int, n_horizons: int, n_tod: int,
                 dropout: float = 0.1, **_):
        super().__init__()
        self.embed = _Embed(hidden, n_instruments, n_features, patch_len, n_tod)
        self.pos = nn.Parameter(torch.zeros(1, context_len, hidden))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(hidden, num_heads, 4 * hidden, dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden)
        self.head_return = nn.Linear(hidden, n_horizons)
        self.head_volshare = nn.Linear(hidden, n_horizons)
        mask = torch.triu(torch.full((context_len, context_len), float("-inf")), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, patches, inst_id, patch_tod):
        L = patches.shape[1]
        h = self.embed(patches, inst_id, patch_tod) + self.pos[:, :L]
        h = self.norm(self.blocks(h, mask=self.causal_mask[:L, :L], is_causal=True))
        return {"return": self.head_return(h), "volshare": self.head_volshare(h)}


MODELS = {"mlp": TSMlpModel, "transformer": TSCausalTransformer}
