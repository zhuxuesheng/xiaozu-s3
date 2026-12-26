"""UCI front-end for the searchless network (usable from xiangqi GUIs that speak UCI).

    xiaozu-uci                            # Xiaozu-L, downloaded from Hugging Face on first use
    python -m xiaozu.uci --model S        # S, M or L, or a path to a .npz (NumPy) or .pt file

`uci` is answered at once; the network is loaded (downloaded the first time) at the first `isready`
or `go`. If it cannot be loaded, the engine gives the reason in an `info string` and exits with
status 1. Every `go` returns instantly after one forward pass, except that `go infinite` holds its
bestmove until `stop`.  The reported score is derived from the value head (win/draw/loss) and is
informational only.
"""
from __future__ import annotations

import argparse
import math
import sys

from .player import NetPlayer
from .rules import START_FEN, Position, move_to_uci, uci_to_move


class UCIPlayer(NetPlayer):
    """NetPlayer that keeps its last evaluation, so that the info line needs no second forward pass."""

    last = None  # (legal moves, probabilities, wdl) of the last position evaluated

    def evaluate(self, pos, legal=None):
        self.last = super().evaluate(pos, legal)
        return self.last


def wdl_to_cp(wdl) -> int:
    es = float(wdl[0] + 0.5 * wdl[1])
    es = min(max(es, 1e-4), 1 - 1e-4)
    return int(round(-400 * math.log10(1 / es - 1)))


def load(model: str, device: str) -> UCIPlayer:
    """The network, or else exit with status 1 after a one-line reason (to the GUI and to stderr)."""
    try:
        return UCIPlayer(model, device=device, guard=True)
    except Exception as e:  # a failed download, a missing or unreadable file, no PyTorch for a .pt file
        msg = " ".join(f"cannot load the network {model}: {str(e) or type(e).__name__}".split())
        print(f"info string {msg}", flush=True)
        print(msg, file=sys.stderr, flush=True)
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description="Xiaozu as a UCI engine: one forward pass per move, no search.")
    ap.add_argument("--model", default="L", help="S, M or L (downloaded once), or a .npz/.pt path (default: L)")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    player = None  # loaded at the first isready or go, so that uci is answered at once
    guard = True
    pos = Position()
    moves: list[str] = []
    held = None  # the bestmove of a `go infinite`, given at `stop`
    out = sys.stdout
    for line in sys.stdin:
        tok = line.strip().split()
        if not tok:
            continue
        cmd = tok[0]
        if cmd == "uci":
            out.write("id name Xiaozu (searchless)\nid author James Liu\n")
            out.write("option name RepetitionGuard type check default true\nuciok\n")
        elif cmd == "isready":
            player = player or load(a.model, a.device)
            out.write("readyok\n")
        elif cmd == "setoption" and len(tok) >= 5 and tok[2].lower() == "repetitionguard":
            guard = tok[4].lower() == "true"
        elif cmd == "ucinewgame":
            pos, moves = Position(), []
        elif cmd == "position":
            if len(tok) > 1 and tok[1] == "startpos":
                fen, rest = START_FEN, tok[2:]
            else:
                j = tok.index("moves") if "moves" in tok else len(tok)
                fen, rest = " ".join(tok[2:j]), tok[j:]
            pos = Position(fen)
            moves = rest[1:] if rest and rest[0] == "moves" else []
            for u in moves:
                pos.push(uci_to_move(u))
        elif cmd == "go":
            player = player or load(a.model, a.device)
            player.guard = guard
            best = "(none)"
            if pos.legal_moves():
                best = move_to_uci(player.choose(pos, moves))
                wdl = player.last[2]  # from the forward pass that chose the move
                w, d, l_ = (int(round(1000 * x)) for x in wdl)
                out.write(f"info depth 1 nodes 1 score cp {wdl_to_cp(wdl)} wdl {w} {d} {l_} pv {best}\n")
            if "infinite" in tok:
                held = best
            else:
                out.write(f"bestmove {best}\n")
        elif cmd == "stop" and held:
            out.write(f"bestmove {held}\n")
            held = None
        elif cmd == "d":
            out.write(str(pos) + "\n" + pos.fen() + "\n")
        elif cmd == "quit":
            break
        out.flush()
    if held:  # quit (or the end of input) during `go infinite`
        out.write(f"bestmove {held}\n")
        out.flush()


if __name__ == "__main__":
    main()
