"""Training-target construction from engine MultiPV labels."""
from __future__ import annotations

import torch

MATE_THRESHOLD = 20000


def utility(sc: torch.Tensor) -> torch.Tensor:
    """Map engine scores (cp, mates encoded as +-(30000 - plies)) to a utility scale where
    faster mates are clearly preferred (100 units per ply) and always beat any cp score."""
    s = sc.float()
    mate = s.abs() > MATE_THRESHOLD
    plies = 30000 - s.abs()
    mate_u = torch.sign(s) * (10000 - 100 * plies.clamp(max=60))
    return torch.where(mate, mate_u, s.clamp(-4000, 4000))


def policy_target(mvn: torch.Tensor, sc: torch.Tensor, alpha: float, temp: float) -> torch.Tensor:
    """Sparse target weights over the K labelled moves.

    mvn [B,K] (-1 = missing), sc [B,K] scores (PV order, best first).
    target = alpha * softmax(utility / temp) + (1 - alpha) * onehot(best)
    """
    valid = mvn >= 0
    u = utility(sc)
    diff = (u - u[:, :1]).clamp(max=0)
    w = torch.exp(diff / temp) * valid
    soft = w / w.sum(1, keepdim=True).clamp(min=1e-9)
    tgt = alpha * soft
    tgt[:, 0] += 1 - alpha
    return tgt * valid
