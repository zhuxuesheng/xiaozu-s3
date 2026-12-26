"""Xiaozu-S3 象棋本地服务：网页界面 + 串口桥（UCI over USB-Serial-JTAG）。

用法（需要带 pyserial 的 python，即 IDF 的 python）：
    <idf_python> play/xiangqi_server.py [--port COM4] [--http 8765] [--no-browser]
然后浏览器打开 http://127.0.0.1:8765
"""
import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "ref"))
import rules  # noqa: E402  (官方规则参考实现)

import serial  # noqa: E402
import serial.tools.list_ports  # noqa: E402


class EngineLink:
    """与 ESP32-S3 板子的 UCI 串口通讯。"""

    def __init__(self, port=None):
        self.port = port or self._find_port()
        self.ser = None
        self.lock = threading.Lock()

    @staticmethod
    def _find_port():
        for p in serial.tools.list_ports.comports():
            if "303A" in (p.hwid or "").upper():
                return p.device
        return "COM4"

    def _send(self, line):
        self.ser.write((line + "\n").encode())
        self.ser.flush()

    def _read_until(self, kw, timeout):
        buf = b""
        t0 = time.time()
        kwb = kw.encode()
        while time.time() - t0 < timeout:
            try:
                b = self.ser.read(256)
            except Exception:
                break
            if b:
                buf += b
                if kwb in buf:
                    return buf.decode("utf-8", "replace")
        return None

    def _ensure(self):
        if self.ser is not None:
            return
        s = serial.Serial(self.port, 115200, timeout=0.05)
        time.sleep(0.2)
        try:
            s.reset_input_buffer()
        except Exception:
            pass
        self.ser = s
        for _ in range(10):
            try:
                self._send("uci")
            except Exception:
                pass
            if self._read_until("uciok", 0.7):
                return
            time.sleep(0.3)
        raise RuntimeError("板子没有响应 uci（检查 USB 线和 COM 口: %s）" % self.port)

    def go(self, fen):
        with self.lock:
            try:
                if self.ser is None:
                    self._ensure()
                self._send("position fen " + fen)
                self._send("go")
                out = self._read_until("bestmove", 25.0)
            except Exception:
                out = None
            if out is None:
                # 重连一次（板子可能掉线/重启过）
                try:
                    self.ser.close()
                except Exception:
                    pass
                self.ser = None
                self._ensure()
                self._send("position fen " + fen)
                self._send("go")
                out = self._read_until("bestmove", 25.0)
            if out is None:
                raise RuntimeError("引擎超时（没等到 bestmove）")
            best = None
            ms = None
            for ln in out.replace("\r", "\n").split("\n"):
                ln = ln.strip()
                if ln.startswith("bestmove"):
                    parts = ln.split()
                    if len(parts) > 1:
                        best = parts[1]
                if ln.startswith("info") and " time " in (" " + ln + " "):
                    parts = ln.split()
                    if "time" in parts:
                        try:
                            ms = int(parts[parts.index("time") + 1])
                        except (ValueError, IndexError):
                            pass
            if not best:
                raise RuntimeError("bestmove 解析失败: %r" % out[-120:])
            return best, ms


class Game:
    def __init__(self, link):
        self.link = link
        self.lock = threading.Lock()
        self.pos = rules.Position(rules.START_FEN)
        self.human = rules.RED
        self.history = []
        self.engine_ms = None
        self.engine_move = None

    @staticmethod
    def _s(c):
        return "red" if c == rules.RED else "black"

    def snapshot(self):
        pos = self.pos
        board = []
        for rank in range(9, -1, -1):
            row = []
            for f in range(9):
                p = pos.board[rank * 9 + f]
                if p == 0:
                    row.append(".")
                else:
                    ch = rules.PIECE_TO_CHAR[abs(p)]
                    row.append(ch.upper() if p > 0 else ch)
            board.append("".join(row))
        legal = []
        if pos.side == self.human:
            legal = [rules.move_to_uci(m) for m in pos.legal_moves()]
        oc = pos.outcome()
        outcome = None
        if oc is not None:
            w, reason = oc
            outcome = {"winner": "red" if w > 0 else ("black" if w < 0 else "draw"), "reason": reason}
        return {
            "fen": pos.fen(),
            "board": board,
            "side": self._s(pos.side),
            "human": self._s(self.human),
            "legal": legal,
            "in_check": bool(pos.in_check()),
            "history": list(self.history),
            "engine_move": self.engine_move,
            "engine_ms": self.engine_ms,
            "outcome": outcome,
        }

    def _engine_ply(self):
        best, ms = self.link.go(self.pos.fen())
        m = rules.uci_to_move(best)
        if m not in self.pos.legal_moves():
            raise RuntimeError("引擎返回了非法着法: %s" % best)
        self.pos.push(m)
        self.history.append(best)
        self.engine_move = best
        self.engine_ms = ms
        return best

    def new_game(self, human):
        with self.lock:
            self.pos = rules.Position(rules.START_FEN)
            self.human = rules.RED if human == "red" else rules.BLACK
            self.history = []
            self.engine_ms = None
            self.engine_move = None
            if self.pos.side != self.human:
                self._engine_ply()
            return self.snapshot()

    def human_move(self, uci):
        with self.lock:
            if self.pos.outcome() is not None:
                raise ValueError("这盘已经结束了，点「新局」再来")
            if self.pos.side != self.human:
                raise ValueError("还没轮到你走")
            m = rules.uci_to_move(uci)
            if m not in self.pos.legal_moves():
                raise ValueError("非法着法: %s" % uci)
            self.pos.push(m)
            self.history.append(uci)
            if self.pos.outcome() is None and self.pos.side != self.human:
                self._engine_ply()
            return self.snapshot()

    def undo(self):
        with self.lock:
            if not self.history:
                raise ValueError("没有可悔的棋")
            self.pos.pop()
            self.history.pop()
            while self.history and self.pos.side != self.human:
                self.pos.pop()
                self.history.pop()
            if self.pos.side != self.human:
                # 人执黑时的第一步：悔棋后让引擎重新走先手
                self._engine_ply()
            self.engine_ms = None
            return self.snapshot()


LINK = None
GAME = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def _body(self):
        try:
            n = int(self.headers.get("Content-Length", "0") or 0)
        except ValueError:
            n = 0
        raw = self.rfile.read(n) if n > 0 else b"{}"
        try:
            return json.loads(raw.decode("utf-8") or "{}")
        except Exception:
            return {}

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            p = os.path.join(HERE, "index.html")
            with open(p, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path in ("/xiangqi_rules.js", "/play/xiangqi_rules.js"):
            p = os.path.join(HERE, "xiangqi_rules.js")
            with open(p, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/javascript; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(data)
        elif self.path == "/api/status":
            self._json(GAME.snapshot())
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        body = self._body()
        try:
            if self.path == "/api/new":
                self._json(GAME.new_game(body.get("human", "red")))
            elif self.path == "/api/move":
                self._json(GAME.human_move(body.get("uci", "")))
            elif self.path == "/api/engine":
                fen = body.get("fen", "")
                rules.Position(fen)  # validate FEN only; rules live in the page now
                best, ms = LINK.go(fen)
                self._json({"bestmove": best, "ms": ms})
            elif self.path == "/api/undo":
                self._json(GAME.undo())
            else:
                self._json({"error": "not found"}, 404)
        except Exception as e:  # noqa: BLE001
            self._json({"error": str(e)}, 400)


def main():
    global LINK, GAME
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None, help="串口, 默认自动找 VID 303A")
    ap.add_argument("--http", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    LINK = EngineLink(args.port)
    GAME = Game(LINK)
    try:
        LINK._ensure()
        print("串口 OK:", LINK.port)
    except Exception as e:  # noqa: BLE001
        print("警告: 板子暂时连不上（页面里点「新局」时会重试）:", e)

    url = "http://127.0.0.1:%d/" % args.http
    print("象棋界面:", url)
    print("按 Ctrl+C 退出")
    if not args.no_browser:
        try:
            import webbrowser
            threading.Timer(0.6, lambda: webbrowser.open(url)).start()
        except Exception:
            pass
    srv = ThreadingHTTPServer(("127.0.0.1", args.http), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
