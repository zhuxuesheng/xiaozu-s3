"""Generate golden test vectors from the official Xiaozu Python reference.

Outputs tests/rules_vectors.txt used to verify the C port of rules + encoding
+ attack features. Deterministic (fixed RNG seed).
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from ref.rules import Position, START_FEN, perft, move_to_uci
from ref.geometry import encode_position
from ref.np_infer import NumpyAttackFeatures

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests", "rules_vectors.txt")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

attack = NumpyAttackFeatures()


def collect(pos):
    legal = sorted(pos.legal_moves())
    tok = encode_position(pos.board, pos.side)
    feats = attack(tok[None])[0]  # [90,4]
    return legal, tok, feats


def main():
    positions = []

    # 1. start position
    positions.append(("start", Position(START_FEN)))

    # 2. deterministic random playouts, sample positions at various plies
    rng = random.Random(20261226)
    for g in range(40):
        p = Position(START_FEN)
        for ply in range(60):
            legal = p.legal_moves()
            if not legal:
                break
            # biased toward variety: sometimes random, sometimes capture
            if ply % 4 == 0 and rng.random() < 0.5:
                caps = [m for m in legal if p.board[m % 90] != 0]
                m = rng.choice(caps) if caps else rng.choice(legal)
            else:
                m = rng.choice(legal)
            if ply in (0, 1, 2, 5, 10, 20, 35, 50):
                positions.append((f"g{g}_p{ply}", p.copy()))
            p.push(m)

    with open(OUT, "w", encoding="ascii") as f:
        f.write(f"N={len(positions)}\n")
        for name, pos in positions:
            legal, tok, feats = collect(pos)
            f.write(f"--- {name}\n")
            f.write(f"FEN {pos.fen()}\n")
            f.write(f"SIDE {1 if pos.side == 1 else -1}\n")
            f.write("LEGAL " + " ".join(str(m) for m in legal) + "\n")
            f.write("TOKENS " + " ".join(str(int(v)) for v in tok) + "\n")
            f.write("FEATS " + " ".join(str(int(v)) for v in feats.reshape(-1)) + "\n")

    # perft golden values from start position
    s = Position(START_FEN)
    perft_vals = [perft(s, d) for d in range(1, 5)]
    with open(os.path.join(os.path.dirname(OUT), "perft.txt"), "w") as f:
        for d, v in enumerate(perft_vals, 1):
            f.write(f"{d} {v}\n")

    print(f"wrote {len(positions)} positions to {OUT}")
    print("start perft:", perft_vals)


if __name__ == "__main__":
    main()
