"""Minimal UCI client for Pikafish (or any xiangqi UCI engine)."""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field

MATE_SCORE = 30000  # mate scores are mapped to +-(MATE_SCORE - plies_to_mate)


@dataclass
class PV:
    move: str
    score: int          # centipawns from the side to move; mates mapped to +-(MATE_SCORE - ply)
    mate: int | None    # moves to mate (signed, UCI convention) or None
    depth: int
    pv: list[str] = field(default_factory=list)
    wdl: tuple[int, int, int] | None = None


@dataclass
class SearchResult:
    bestmove: str
    pvs: list[PV]       # sorted by multipv index (best first)
    nodes: int
    time_ms: int


def default_pikafish_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    exe = "pikafish.exe" if os.name == "nt" else "pikafish"
    return os.environ.get("PIKAFISH", os.path.join(root, "external", "Pikafish", "src", exe))


class UCIEngine:
    def __init__(self, path: str | None = None, options: dict | None = None, low_priority: bool = False):
        path = path or default_pikafish_path()
        self.path = path
        flags = 0
        if low_priority and os.name == "nt":
            flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS
        self.proc = subprocess.Popen(
            [path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1, cwd=os.path.dirname(path) or None, creationflags=flags,
        )
        if low_priority and os.name != "nt":
            try:
                os.setpriority(os.PRIO_PROCESS, self.proc.pid, 10)
            except Exception:
                pass
        self._send("uci")
        self._read_until("uciok")
        for k, v in (options or {}).items():
            self.set_option(k, v)
        self.isready()

    def _send(self, cmd: str) -> None:
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _readline(self) -> str:
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("engine terminated unexpectedly")
        return line.rstrip("\r\n")

    def _read_until(self, token: str) -> list[str]:
        lines = []
        while True:
            line = self._readline()
            lines.append(line)
            if line.startswith(token):
                return lines

    def set_option(self, name: str, value) -> None:
        if isinstance(value, bool):
            value = "true" if value else "false"
        self._send(f"setoption name {name} value {value}")

    def isready(self) -> None:
        self._send("isready")
        self._read_until("readyok")

    def new_game(self) -> None:
        self._send("ucinewgame")
        self.isready()

    def position(self, fen: str, moves: list[str] | None = None) -> None:
        cmd = f"position fen {fen}"
        if moves:
            cmd += " moves " + " ".join(moves)
        self._send(cmd)

    def go(self, fen: str, moves: list[str] | None = None, depth: int | None = None,
           nodes: int | None = None, movetime: int | None = None, multipv: int = 1,
           searchmoves: list[str] | None = None) -> SearchResult:
        self.position(fen, moves)
        if multipv != getattr(self, "_multipv", 1):
            self.set_option("MultiPV", multipv)
            self._multipv = multipv
        cmd = "go"
        if depth is not None:
            cmd += f" depth {depth}"
        if nodes is not None:
            cmd += f" nodes {nodes}"
        if movetime is not None:
            cmd += f" movetime {movetime}"
        if searchmoves:
            cmd += " searchmoves " + " ".join(searchmoves)
        self._send(cmd)
        best: dict[int, PV] = {}
        nodes_n = time_ms = 0
        while True:
            line = self._readline()
            if line.startswith("bestmove"):
                bm = line.split()[1]
                break
            if not line.startswith("info") or " pv " not in line or " score " not in line:
                continue
            tok = line.split()
            if "lowerbound" in tok or "upperbound" in tok:
                continue
            d = {}
            i = 1
            while i < len(tok):
                t = tok[i]
                if t == "pv":
                    d["pv"] = tok[i + 1:]
                    break
                if t == "score":
                    d["score_type"], d["score_val"] = tok[i + 1], int(tok[i + 2])
                    i += 3
                    continue
                if t == "wdl":
                    d["wdl"] = (int(tok[i + 1]), int(tok[i + 2]), int(tok[i + 3]))
                    i += 4
                    continue
                if t in ("depth", "seldepth", "multipv", "nodes", "time", "nps", "hashfull", "tbhits"):
                    d[t] = int(tok[i + 1])
                    i += 2
                    continue
                i += 1
            if "pv" not in d or not d["pv"]:
                continue
            mpv = d.get("multipv", 1)
            if d["score_type"] == "mate":
                mate = d["score_val"]
                score = (MATE_SCORE - (2 * mate - 1)) if mate > 0 else (-MATE_SCORE - 2 * mate)
            else:
                mate = None
                score = d["score_val"]
            best[mpv] = PV(d["pv"][0], score, mate, d.get("depth", 0), d["pv"], d.get("wdl"))
            nodes_n = d.get("nodes", nodes_n)
            time_ms = d.get("time", time_ms)
        pvs = [best[k] for k in sorted(best)]
        return SearchResult(bm, pvs, nodes_n, time_ms)

    def perft_moves(self, fen: str, moves: list[str] | None = None) -> list[str]:
        """Legal moves according to the engine (via `go perft 1`)."""
        self.position(fen, moves)
        self._send("go perft 1")
        out = []
        while True:
            line = self._readline()
            if line.startswith("Nodes searched"):
                break
            if ":" in line and not line.startswith("info"):
                mv = line.split(":")[0].strip()
                if len(mv) == 4:
                    out.append(mv)
        return out

    def close(self) -> None:
        try:
            self._send("quit")
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
