"""Tiny transformer policy/value network for xiangqi.

Input : 90 square tokens (normalised so the side to move is at the bottom).
Output: policy logits over 8100 (from, to) pairs and WDL logits.

Architecture
------------
* token embedding (15 piece classes) + learned absolute square embedding
* N pre-norm transformer blocks; attention logits get a learned 2-D *relative*
  position bias (per layer, per head, indexed by (d_rank, d_file)), which lets
  heads specialise in rook/cannon lines, horse jumps, palace moves, ...
  Optionally a learned absolute 90x90 bias per head shared by all layers.
* policy head: bilinear from-square x to-square scores plus a static 8100-way
  bias (the Lc0-style "attention policy").
* value head: mean-pool -> MLP -> win/draw/loss logits.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoding import NFEAT_CLASSES, NSQ, NTOKENS


@dataclass
class ModelConfig:
    d_model: int = 128
    n_layers: int = 8
    n_heads: int = 8
    ffn_mult: float = 4.0
    policy_dim: int = 128
    value_dim: int = 128
    abs_bias: bool = False      # shared absolute 90x90 attention bias per head
    swiglu: bool = False
    dropout: float = 0.0
    attack_feats: bool = False  # add per-square attack-map embeddings (see encoding.AttackFeatures)
    reply_head: bool = False    # auxiliary training-only head predicting the opponent's expected reply
    value_detach: bool = False  # train the value head on detached trunk features (policy keeps all capacity)

    def to_dict(self):
        return asdict(self)


def _rel_index() -> torch.Tensor:
    r = torch.arange(NSQ) // 9
    f = torch.arange(NSQ) % 9
    dr = r[None, :] - r[:, None] + 9   # 0..18
    df = f[None, :] - f[:, None] + 8   # 0..16
    return dr * 17 + df                # [90, 90] in 0..322


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d, h = cfg.d_model, cfg.n_heads
        self.h = h
        self.n1 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.n2 = nn.RMSNorm(d)
        hidden = int(cfg.ffn_mult * d)
        self.swiglu = cfg.swiglu
        if cfg.swiglu:
            hidden = int(hidden * 2 / 3)
            self.ff1 = nn.Linear(d, 2 * hidden)
        else:
            self.ff1 = nn.Linear(d, hidden)
        self.ff2 = nn.Linear(hidden, d)
        self.rel = nn.Parameter(torch.zeros(h, 19 * 17))
        self.drop = cfg.dropout

    def forward(self, x: torch.Tensor, rel_idx: torch.Tensor, abs_bias: torch.Tensor | None) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        bias = self.rel[:, rel_idx]  # [H, T, T]
        if abs_bias is not None:
            bias = bias + abs_bias
        bias = bias.unsqueeze(0).to(q.dtype)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias,
                                           dropout_p=self.drop if self.training else 0.0)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        y = self.ff1(self.n2(x))
        if self.swiglu:
            g, u = y.chunk(2, dim=-1)
            y = F.silu(g) * u
        else:
            y = F.gelu(y)
        y = self.ff2(y)
        if self.drop and self.training:
            y = F.dropout(y, self.drop)
        return x + y


class XiangqiNet(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.tok = nn.Embedding(NTOKENS, d)
        self.pos = nn.Parameter(torch.zeros(NSQ, d))
        if cfg.attack_feats:
            self.feat = nn.Embedding(sum(NFEAT_CLASSES), d)
            offs = torch.tensor([0] + list(NFEAT_CLASSES[:-1])).cumsum(0)
            self.register_buffer("feat_off", offs, persistent=False)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.abs_bias = nn.Parameter(torch.zeros(cfg.n_heads, NSQ, NSQ)) if cfg.abs_bias else None
        self.nf = nn.RMSNorm(d)
        self.pq = nn.Linear(d, cfg.policy_dim)
        self.pk = nn.Linear(d, cfg.policy_dim)
        self.pbias = nn.Parameter(torch.zeros(NSQ * NSQ))
        if cfg.reply_head:
            self.rq = nn.Linear(d, cfg.policy_dim)
            self.rk = nn.Linear(d, cfg.policy_dim)
        self.v1 = nn.Linear(d, cfg.value_dim)
        self.v2 = nn.Linear(cfg.value_dim, 3)
        self.register_buffer("rel_idx", _rel_index(), persistent=False)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
        nn.init.normal_(self.pos, std=0.02)
        scale = 0.02 / math.sqrt(2 * self.cfg.n_layers)
        for b in self.blocks:
            nn.init.normal_(b.proj.weight, std=scale)
            nn.init.normal_(b.ff2.weight, std=scale)

    def forward(self, tokens: torch.Tensor, feats: torch.Tensor | None = None, with_reply: bool = False):
        """tokens [B, 90] (int), feats [B, 90, 4] (if attack_feats) -> (policy [B, 8100], wdl [B, 3])."""
        x = self.tok(tokens.long()) + self.pos
        if self.cfg.attack_feats:
            x = x + self.feat(feats.long() + self.feat_off).sum(2)
        for b in self.blocks:
            x = b(x, self.rel_idx, self.abs_bias)
        x = self.nf(x)
        q = self.pq(x)
        k = self.pk(x)
        logits = torch.matmul(q, k.transpose(1, 2)) * (q.shape[-1] ** -0.5)
        logits = logits.flatten(1) + self.pbias
        pooled = x.mean(1)
        v = self.v2(F.gelu(self.v1(pooled.detach() if self.cfg.value_detach else pooled)))
        if with_reply:
            rq, rk = self.rq(x), self.rk(x)
            reply = (torch.matmul(rq, rk.transpose(1, 2)) * (rq.shape[-1] ** -0.5)).flatten(1)
            return logits, v, reply
        return logits, v


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
