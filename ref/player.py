"""Players: the searchless network, Pikafish, and simple baselines."""
from __future__ import annotations

import random

import numpy as np

from .engine import UCIEngine
from .geometry import encode_position, normalise_move
from .rules import START_FEN, Position, move_to_uci

PIECE_VALUE = {0: 0, 1: 0, 2: 2, 3: 2, 4: 4, 5: 9, 6: 4.5, 7: 1}


def load_model(path: str, device="cpu", use_ema: bool = True):
    import torch
    from .model import ModelConfig, XiangqiNet
    ck = torch.load(path, map_location=device)
    model = XiangqiNet(ModelConfig(**ck["cfg"]))
    sd = ck["ema"] if (use_ema and "ema" in ck) else ck["model"]
    model.load_state_dict(sd)
    model.to(device).eval()
    return model


def repeats(pos: Position, m: int) -> bool:
    """Would m recreate a position that already occurred in this game (since the last capture)?"""
    pos.push(m)
    k = pos.key
    rep = False
    if not pos.history[-1][3]:
        for key, _, _, irrev in reversed(pos.history[:-1]):
            if key == k:
                rep = True
                break
            if irrev:
                break
    pos.pop()
    return rep


def loses_by_rule(pos: Position, m: int) -> bool:
    """Would m complete a repetition that the rules score as a loss for the mover (perpetual check)?"""
    mover = pos.side
    pos.push(m)
    try:
        out = pos.repetition_outcome()
    finally:
        pos.pop()
    return out is not None and out == -mover


def continues_perpetual(pos: Position, m: int) -> bool:
    """Would m keep up a perpetual check?  That is: m gives check and recreates an earlier position,
    every one of the mover's moves since then gave check, and the opponent's did not all give check.
    The opponent could then complete the third repetition, which loses for the checking side, so
    the guard deviates as soon as the cycle first repeats rather than waiting for the third time."""
    mover = pos.side
    pos.push(m)
    try:
        h = pos.history
        if h[-1][3] or not h[-1][2]:  # irreversible, or not a check
            return False
        key = h[-1][0]
        opp_moved, opp_all_checks = False, True
        for i in range(len(h) - 2, -1, -1):
            k, who, check, irrev = h[i]
            if k == key:
                return not (opp_moved and opp_all_checks)  # mutual perpetual check is a draw
            if who == mover:
                if not check:
                    return False
            else:
                opp_moved = True
                opp_all_checks = opp_all_checks and check
            if irrev:
                return False
        return False
    finally:
        pos.pop()


class NetPlayer:
    """Plays the legal move with the highest policy probability -- a single forward pass, no search.

    guard: optional repetition guard.  The network has no game history, so it cannot know
    that a move repeats a previous position.  With the guard on, if the top move would
    repeat an earlier position, the best non-repeating move is played instead provided its
    probability is at least `guard_ratio` x the top move's.  A move that would complete a
    repetition scored as a loss by rule (perpetual check), or keep up a perpetual check that
    the opponent can complete, is never played if any other move avoids it.  This consults only
    the game record and the rules (like a human player would), never an evaluation of future
    positions.
    """

    name = "net"

    def __init__(self, model_or_path, device="cpu", guard: bool = True, guard_ratio: float = 0.1,
                 temperature: float = 0.0, seed: int = 0):
        self.np_net = None
        if isinstance(model_or_path, str):
            from .hub import model_path  # "S", "M", "L": the released networks, downloaded once
            model_or_path = model_path(model_or_path)
        if isinstance(model_or_path, str) and model_or_path.endswith(".npz"):
            from .np_infer import NumpyNet  # torch-free path
            self.np_net = NumpyNet(model_or_path)
            self.model, self.attack = None, None
        else:
            from .encoding import AttackFeatures
            self.model = load_model(model_or_path, device) if isinstance(model_or_path, str) else model_or_path
            self.attack = AttackFeatures(device) if self.model.cfg.attack_feats else None
        self.device = device
        self.guard, self.guard_ratio = guard, guard_ratio
        self.temperature = temperature
        self.rng = np.random.default_rng(seed)

    def evaluate(self, pos: Position, legal: list[int] | None = None):
        if self.np_net is not None:
            return self.np_net.evaluate(pos, legal)
        import torch
        legal = pos.legal_moves() if legal is None else legal
        with torch.inference_mode():
            tok = torch.from_numpy(encode_position(pos.board, pos.side)).unsqueeze(0).to(self.device)
            logits, v = self.model(tok, self.attack(tok) if self.attack else None)
            idx = torch.tensor([normalise_move(m, pos.side) for m in legal], device=self.device)
            p = torch.softmax(logits[0, idx].float(), 0).cpu().numpy()
            wdl = torch.softmax(v[0].float(), 0).cpu().numpy()
        return legal, p, wdl

    def choose(self, pos: Position, moves_uci: list[str] | None = None) -> int:
        legal, p, _ = self.evaluate(pos)
        if self.temperature > 0:
            q = p ** (1.0 / self.temperature)
            return legal[self.rng.choice(len(legal), p=q / q.sum())]
        order = np.argsort(-p)
        best = legal[order[0]]
        if self.guard:
            for j in order:  # prefer a reasonably likely move that does not repeat
                if p[j] < self.guard_ratio * p[order[0]]:
                    break
                if not repeats(pos, legal[j]):
                    return legal[j]
            for j in order:  # otherwise never walk into a loss by rule, nor keep up a perpetual check
                if not loses_by_rule(pos, legal[j]) and not continues_perpetual(pos, legal[j]):
                    return legal[j]
            for j in order:
                if not loses_by_rule(pos, legal[j]):
                    return legal[j]
        return best


class EnginePlayer:
    """Pikafish limited by nodes (and/or depth). Receives the full move history."""

    def __init__(self, nodes: int | None = None, depth: int | None = None, hash_mb: int = 16, path=None):
        self.nodes, self.depth = nodes, depth
        self.eng = UCIEngine(path, options={"Threads": 1, "Hash": hash_mb}, low_priority=True)
        self.name = f"pikafish_n{nodes}" if nodes else f"pikafish_d{depth}"

    def new_game(self):
        self.eng.new_game()

    def choose(self, pos: Position, moves_uci: list[str]) -> int:
        from .rules import uci_to_move
        r = self.eng.go(START_FEN, moves_uci, nodes=self.nodes, depth=self.depth)
        return uci_to_move(r.bestmove)

    def close(self):
        self.eng.close()


class RandomPlayer:
    name = "random"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def choose(self, pos, moves_uci=None):
        return self.rng.choice(pos.legal_moves())


class GreedyPlayer:
    """Captures the most valuable piece available (ties/no capture: random)."""
    name = "greedy"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def choose(self, pos, moves_uci=None):
        legal = pos.legal_moves()
        best = max(PIECE_VALUE[abs(pos.board[m % 90])] for m in legal)
        return self.rng.choice([m for m in legal if PIECE_VALUE[abs(pos.board[m % 90])] == best])


def play_game(red, black, opening: list[str], max_plies: int = 400):
    """Returns (result from Red's view, reason, plies, uci move list)."""
    from .rules import uci_to_move
    pos = Position()
    moves = []
    for u in opening:
        pos.push(uci_to_move(u))
        moves.append(u)
    for pl in (red, black):
        if hasattr(pl, "new_game"):
            pl.new_game()
    while True:
        legal = pos.legal_moves()
        out = pos.outcome(legal)
        if out:
            return out[0], out[1], len(moves), moves
        if len(moves) >= max_plies:
            return 0, "max plies", len(moves), moves
        player = red if pos.side == 1 else black
        m = player.choose(pos, moves)
        if m not in legal:
            raise RuntimeError(f"{player.name} played illegal move {move_to_uci(m)}")
        pos.push(m)
        moves.append(move_to_uci(m))
