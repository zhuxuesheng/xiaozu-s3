"""Torch (GPU-friendly) encoders built on xiaozu.geometry: tokens, move masks, attack features."""
from __future__ import annotations

import numpy as np
import torch

from .geometry import *  # noqa: F401,F403  (re-export constants and helpers)
from .geometry import (FLIP_MOVE, FLIP_SQ, MIRROR_MOVE, MIRROR_SQ, MOVE_FROM, MOVE_TO, NSQ, NTOKENS,
                       VALUE_CLASS, _geometry)
from .rules import ADVISOR, CANNON, ELEPHANT, HORSE, KING, PAWN, ROOK


class MoveMasker:
    """Computes pseudo-legal move masks for batches of token boards on any device."""

    def __init__(self, device="cpu"):
        block, line, horse, eleph, adv, king, pawn = _geometry()
        self.device = torch.device(device)
        dt = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.block = torch.tensor(block, dtype=dt, device=device)
        t = lambda x: torch.tensor(x, device=device)  # noqa: E731
        self.line, self.horse, self.eleph = t(line), t(horse), t(eleph)
        self.adv, self.king, self.pawn = t(adv), t(king), t(pawn)
        self.frm = torch.tensor(MOVE_FROM, device=device)
        self.to = torch.tensor(MOVE_TO, device=device)

    @torch.no_grad()
    def __call__(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: [B, 90] integer tensor -> bool mask [B, 8100]."""
        occ = (tokens != 0).to(self.block.dtype)
        cnt = (occ @ self.block).round().to(torch.uint8)  # pieces on blocking squares
        pf = tokens[:, self.frm]
        pt = tokens[:, self.to]
        dest_own = (pt >= 1) & (pt <= 7)
        dest_enemy = pt >= 8
        dest_empty = pt == 0
        free = cnt == 0
        ok = (pf == ROOK) & self.line & free
        ok |= (pf == CANNON) & self.line & ((free & dest_empty) | ((cnt == 1) & dest_enemy))
        ok |= (pf == HORSE) & self.horse & free
        ok |= (pf == ELEPHANT) & self.eleph & free
        ok |= (pf == ADVISOR) & self.adv
        ok |= (pf == KING) & self.king
        ok |= (pf == PAWN) & self.pawn
        return ok & ~dest_own


class AttackFeatures:
    """Per-square attack maps from the side to move's point of view (vectorised, any device).

    For every square: number of our pieces attacking it (capped at 3), number of theirs,
    and the value class of our / their least valuable attacker.  "Attack" means the piece
    could capture on that square if an enemy stood there (so defended own pieces count);
    cannons need exactly one screen.  King safety / pins are ignored (pseudo-legal).
    """

    def __init__(self, device="cpu"):
        block, line, horse, eleph, adv, king, pawn = _geometry()
        self.device = torch.device(device)
        dt = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.block = torch.tensor(block, dtype=dt, device=device)
        t = lambda x: torch.tensor(x, device=device)  # noqa: E731
        self.line, self.horse, self.eleph = t(line), t(horse), t(eleph)
        self.adv, self.king, self.pawn = t(adv), t(king), t(pawn)
        self.frm = torch.tensor(MOVE_FROM, device=device)
        self.flip_sq = torch.tensor(FLIP_SQ, device=device)
        self.vclass = torch.tensor(VALUE_CLASS, device=device)
        swap = np.arange(NTOKENS)
        swap[1:8], swap[8:15] = np.arange(8, 15), np.arange(1, 8)
        self.swap = torch.tensor(swap, device=device)

    def _ours(self, tokens: torch.Tensor):
        occ = (tokens != 0).to(self.block.dtype)
        cnt = (occ @ self.block).round().to(torch.uint8)
        pf = tokens[:, self.frm].long()
        free = cnt == 0
        att = (pf == ROOK) & self.line & free
        att |= (pf == CANNON) & self.line & (cnt == 1)
        att |= (pf == HORSE) & self.horse & free
        att |= (pf == ELEPHANT) & self.eleph & free
        att |= (pf == ADVISOR) & self.adv
        att |= (pf == KING) & self.king
        att |= (pf == PAWN) & self.pawn
        B = tokens.shape[0]
        att = att.view(B, NSQ, NSQ)                      # [B, from, to]
        n = att.sum(1).clamp(max=3)                       # attackers per target square
        val = self.vclass[pf.clamp(max=7)].view(B, NSQ, NSQ)
        mv = torch.where(att, val, torch.full_like(val, 99)).amin(1)
        mv = torch.where(mv == 99, torch.zeros_like(mv), mv)
        return n, mv

    @torch.no_grad()
    def __call__(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens [B,90] -> uint8 features [B,90,4]."""
        tokens = tokens.long()
        n_us, mv_us = self._ours(tokens)
        opp = self.swap[tokens[:, self.flip_sq]]          # opponent's view: flip ranks, swap colours
        n_th, mv_th = self._ours(opp)
        n_th, mv_th = n_th[:, self.flip_sq], mv_th[:, self.flip_sq]
        return torch.stack([n_us, n_th, mv_us, mv_th], dim=-1).to(torch.uint8)


class Encoder:
    """Turns raw stored boards (+red/-black ints) into normalised tokens and moves (vectorised, any device)."""

    def __init__(self, device="cpu"):
        self.device = torch.device(device)
        self.flip_sq = torch.tensor(FLIP_SQ, device=device)
        self.mirror_sq = torch.tensor(MIRROR_SQ, device=device)
        self.flip_move = torch.tensor(FLIP_MOVE, device=device)
        self.mirror_move = torch.tensor(MIRROR_MOVE, device=device)

    @torch.no_grad()
    def tokens(self, board: torch.Tensor, side: torch.Tensor, mirror: torch.Tensor | None = None) -> torch.Tensor:
        """board [B,90] int8 (+red/-black), side [B] (+1/-1), mirror [B] bool -> tokens [B,90] uint8."""
        b = board.long()
        black = side < 0
        if black.any():
            b = torch.where(black[:, None], -b[:, self.flip_sq], b)
        if mirror is not None and mirror.any():
            b = torch.where(mirror[:, None], b[:, self.mirror_sq], b)
        tok = torch.where(b > 0, b, torch.where(b < 0, 7 - b, torch.zeros_like(b)))
        return tok.to(torch.uint8)

    @torch.no_grad()
    def moves(self, mv: torch.Tensor, side: torch.Tensor, mirror: torch.Tensor | None = None) -> torch.Tensor:
        """mv [B,K] raw move ids (-1 = none) -> normalised ids (-1 kept)."""
        valid = mv >= 0
        m = mv.long().clamp(min=0)
        black = (side < 0)[:, None].expand_as(m)
        m = torch.where(black, self.flip_move[m], m)
        if mirror is not None:
            m = torch.where(mirror[:, None].expand_as(m), self.mirror_move[m], m)
        return torch.where(valid, m, torch.full_like(m, -1))
