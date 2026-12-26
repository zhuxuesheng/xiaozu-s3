/* Xiaozu: xiangqi rules + searchless network inference in plain JavaScript (browser or Node).
   Mirrors xiaozu/rules.py and xiaozu/model.py; weights come from scripts/export_web.py. */
(function (root) {
  'use strict';
  const KING = 1, ADVISOR = 2, ELEPHANT = 3, HORSE = 4, ROOK = 5, CANNON = 6, PAWN = 7;
  const RED = 1, BLACK = -1;
  const FILES = 'abcdefghi';
  const START_FEN = 'rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1';
  const CHAR2P = { k: 1, a: 2, b: 3, e: 3, n: 4, h: 4, r: 5, c: 6, p: 7 };
  const P2CHAR = ['', 'k', 'a', 'b', 'n', 'r', 'c', 'p'];
  const sq = (r, f) => r * 9 + f;
  const onb = (r, f) => r >= 0 && r < 10 && f >= 0 && f < 9;
  const palace = (r, f, c) => f >= 3 && f <= 5 && (c === RED ? r <= 2 : r >= 7);
  const ownHalf = (r, c) => (c === RED ? r <= 4 : r >= 5);
  const ci = (c) => (c === RED ? 0 : 1);

  // ---- geometry tables ----------------------------------------------------
  const RAYS = [], HORSE_MOVES = [], HORSE_ATT = [];
  const KING_MOVES = [[], []], ADV_MOVES = [[], []], ELE_MOVES = [[], []], PAWN_MOVES = [[], []];
  for (let s = 0; s < 90; s++) { HORSE_ATT.push([]); }
  for (let s = 0; s < 90; s++) {
    const r = Math.floor(s / 9), f = s % 9;
    RAYS.push([[1, 0], [-1, 0], [0, 1], [0, -1]].map(([dr, df]) => {
      const ray = []; let rr = r + dr, ff = f + df;
      while (onb(rr, ff)) { ray.push(sq(rr, ff)); rr += dr; ff += df; }
      return ray;
    }));
    const hm = [];
    for (const [dr, df, lr, lf] of [[2, 1, 1, 0], [2, -1, 1, 0], [-2, 1, -1, 0], [-2, -1, -1, 0],
      [1, 2, 0, 1], [-1, 2, 0, 1], [1, -2, 0, -1], [-1, -2, 0, -1]]) {
      if (onb(r + dr, f + df)) hm.push([sq(r + dr, f + df), sq(r + lr, f + lf)]);
    }
    HORSE_MOVES.push(hm);
    for (const c of [RED, BLACK]) {
      const k = ci(c);
      KING_MOVES[k].push([[1, 0], [-1, 0], [0, 1], [0, -1]].filter(([dr, df]) => onb(r + dr, f + df) && palace(r + dr, f + df, c)).map(([dr, df]) => sq(r + dr, f + df)));
      ADV_MOVES[k].push([[1, 1], [1, -1], [-1, 1], [-1, -1]].filter(([dr, df]) => onb(r + dr, f + df) && palace(r + dr, f + df, c)).map(([dr, df]) => sq(r + dr, f + df)));
      ELE_MOVES[k].push([[2, 2], [2, -2], [-2, 2], [-2, -2]].filter(([dr, df]) => onb(r + dr, f + df) && ownHalf(r + dr, c)).map(([dr, df]) => [sq(r + dr, f + df), sq(r + dr / 2, f + df / 2)]));
      const fwd = c === RED ? 1 : -1, pm = [];
      if (onb(r + fwd, f)) pm.push(sq(r + fwd, f));
      if (!ownHalf(r, c)) for (const df of [1, -1]) if (onb(r, f + df)) pm.push(sq(r, f + df));
      PAWN_MOVES[k].push(pm);
    }
  }
  for (let h = 0; h < 90; h++) for (const [to, leg] of HORSE_MOVES[h]) HORSE_ATT[to].push([h, leg]);

  const sqName = (s) => FILES[s % 9] + Math.floor(s / 9);
  const moveToUci = (m) => sqName(Math.floor(m / 90)) + sqName(m % 90);
  const uciToMove = (u) => sq(+u[1], FILES.indexOf(u[0])) * 90 + sq(+u[3], FILES.indexOf(u[2]));
  const flipSq = (s) => (9 - Math.floor(s / 9)) * 9 + (s % 9);

  class Position {
    constructor(fen = START_FEN) { this.setFen(fen); }
    setFen(fen) {
      const parts = fen.trim().split(/\s+/), rows = parts[0].split('/');
      this.board = new Int8Array(90);
      rows.forEach((row, i) => {
        let f = 0;
        for (const ch of row) {
          if (/\d/.test(ch)) { f += +ch; continue; }
          const t = CHAR2P[ch.toLowerCase()];
          this.board[sq(9 - i, f)] = ch === ch.toUpperCase() ? t : -t; f++;
        }
      });
      this.side = (parts[1] || 'w') === 'b' ? BLACK : RED;
      this.halfmove = +(parts[4] || 0);
      this.kings = [this.board.indexOf(KING), this.board.indexOf(-KING)];
      this.stack = []; this.history = [];
    }
    key() { return this.board.join('') + this.side; }
    fen() {
      const rows = [];
      for (let r = 9; r >= 0; r--) {
        let row = '', e = 0;
        for (let f = 0; f < 9; f++) {
          const p = this.board[sq(r, f)];
          if (!p) { e++; continue; }
          if (e) { row += e; e = 0; }
          row += p > 0 ? P2CHAR[p].toUpperCase() : P2CHAR[-p];
        }
        rows.push(row + (e ? e : ''));
      }
      return rows.join('/') + (this.side === RED ? ' w' : ' b') + ' - - ' + this.halfmove + ' 1';
    }
    attackedKing(c) {
      const b = this.board, k = this.kings[ci(c)];
      if (k < 0) return true;
      const e = -c;
      for (const ray of RAYS[k]) {
        let screened = false;
        for (const s of ray) {
          const p = b[s];
          if (!p) continue;
          if (!screened) { if (p === e * ROOK || p === e * KING) return true; screened = true; }
          else { if (p === e * CANNON) return true; break; }
        }
      }
      for (const [h, leg] of HORSE_ATT[k]) if (b[h] === e * HORSE && b[leg] === 0) return true;
      const front = k + 9 * c;
      if (front >= 0 && front < 90 && b[front] === e * PAWN) return true;
      const f = k % 9;
      if (f > 0 && b[k - 1] === e * PAWN) return true;
      if (f < 8 && b[k + 1] === e * PAWN) return true;
      return false;
    }
    inCheck() { return this.attackedKing(this.side); }
    pseudoMoves() {
      const b = this.board, c = this.side, out = [], k = ci(c);
      for (let s = 0; s < 90; s++) {
        const p = b[s] * c;
        if (p <= 0) continue;
        const base = s * 90;
        if (p === ROOK) {
          for (const ray of RAYS[s]) for (const t of ray) { const q = b[t]; if (!q) out.push(base + t); else { if (q * c < 0) out.push(base + t); break; } }
        } else if (p === CANNON) {
          for (const ray of RAYS[s]) {
            let scr = false;
            for (const t of ray) {
              const q = b[t];
              if (!scr) { if (!q) out.push(base + t); else scr = true; }
              else if (q) { if (q * c < 0) out.push(base + t); break; }
            }
          }
        } else if (p === HORSE) {
          for (const [t, leg] of HORSE_MOVES[s]) if (!b[leg] && b[t] * c <= 0) out.push(base + t);
        } else if (p === PAWN) {
          for (const t of PAWN_MOVES[k][s]) if (b[t] * c <= 0) out.push(base + t);
        } else if (p === ELEPHANT) {
          for (const [t, eye] of ELE_MOVES[k][s]) if (!b[eye] && b[t] * c <= 0) out.push(base + t);
        } else if (p === ADVISOR) {
          for (const t of ADV_MOVES[k][s]) if (b[t] * c <= 0) out.push(base + t);
        } else {
          for (const t of KING_MOVES[k][s]) if (b[t] * c <= 0) out.push(base + t);
        }
      }
      return out;
    }
    legalMoves() {
      const b = this.board, c = this.side, out = [];
      for (const m of this.pseudoMoves()) {
        const fr = Math.floor(m / 90), to = m % 90, mv = b[fr], cap = b[to];
        b[to] = mv; b[fr] = 0;
        if (mv * c === KING) this.kings[ci(c)] = to;
        const ok = !this.attackedKing(c);
        if (mv * c === KING) this.kings[ci(c)] = fr;
        b[fr] = mv; b[to] = cap;
        if (ok) out.push(m);
      }
      return out;
    }
    push(m) {
      const b = this.board, fr = Math.floor(m / 90), to = m % 90, mv = b[fr], cap = b[to];
      this.stack.push([m, cap, this.halfmove]);
      if (cap && Math.abs(cap) === KING) this.kings[ci(-this.side)] = -1;
      b[to] = mv; b[fr] = 0;
      if (Math.abs(mv) === KING) this.kings[ci(this.side)] = to;
      const mover = this.side;
      this.side = -this.side;
      this.halfmove = cap ? 0 : this.halfmove + 1;
      this.history.push([this.key(), mover, this.attackedKing(this.side), !!cap]);
    }
    pop() {
      const [m, cap, hm] = this.stack.pop();
      this.history.pop();
      const b = this.board, fr = Math.floor(m / 90), to = m % 90, mv = b[to];
      b[fr] = mv; b[to] = cap;
      this.side = -this.side;
      if (Math.abs(mv) === KING) this.kings[ci(this.side)] = fr;
      if (cap && Math.abs(cap) === KING) this.kings[ci(-this.side)] = to;
      this.halfmove = hm;
      return m;
    }
    repeats(m) {
      this.push(m);
      const h = this.history, key = h[h.length - 1][0];
      let rep = false;
      if (!h[h.length - 1][3]) for (let i = h.length - 2; i >= 0; i--) { if (h[i][0] === key) { rep = true; break; } if (h[i][3]) break; }
      this.pop();
      return rep;
    }
    losesByRule(m) { // would m complete a repetition scored as a loss for the mover (perpetual check)?
      const mover = this.side;
      this.push(m);
      const r = this.repetitionOutcome();
      this.pop();
      return r !== null && r === -mover;
    }
    continuesPerpetual(m) { // would m keep up a perpetual check (check + repeat, all our moves since then checks)?
      const mover = this.side;
      this.push(m);
      const h = this.history, n = h.length;
      let out = false;
      if (!h[n - 1][3] && h[n - 1][2]) {
        let oppMoved = false, oppAll = true;
        for (let i = n - 2; i >= 0; i--) {
          const [k, who, check, irrev] = h[i];
          if (k === h[n - 1][0]) { out = !(oppMoved && oppAll); break; } // mutual perpetual check is a draw
          if (who === mover) { if (!check) break; } else { oppMoved = true; oppAll = oppAll && check; }
          if (irrev) break;
        }
      }
      this.pop();
      return out;
    }
    repetitionOutcome() {
      const h = this.history;
      if (h.length < 8) return null;
      const key = h[h.length - 1][0], occ = [];
      for (let i = h.length - 1; i >= 0; i--) { if (h[i][0] === key) occ.push(i); if (h[i][3]) break; }
      if (occ.length < 3) return null;
      const checks = { 1: true, '-1': true }, moved = { 1: false, '-1': false };
      for (let i = occ[occ.length - 1] + 1; i < h.length; i++) { moved[h[i][1]] = true; if (!h[i][2]) checks[h[i][1]] = false; }
      const rp = checks[1] && moved[1], bp = checks[-1] && moved[-1];
      if (rp && !bp) return BLACK;
      if (bp && !rp) return RED;
      return 0;
    }
    outcome(legal) {
      legal = legal || this.legalMoves();
      if (!legal.length) return { result: -this.side, reason: this.inCheck() ? 'checkmate' : 'stalemate' };
      const rep = this.repetitionOutcome();
      if (rep !== null) return { result: rep, reason: rep ? 'perpetual check' : 'repetition' };
      if (this.halfmove >= 120) return { result: 0, reason: '60-move rule' };
      if (!this.board.some((p) => [HORSE, ROOK, CANNON, PAWN].includes(Math.abs(p)))) return { result: 0, reason: 'insufficient material' };
      return null;
    }
  }

  // ---- attack-map features (mirror of encoding.AttackFeatures) ----------------
  const VALUE_CLASS = [0, 5, 2, 2, 3, 4, 3, 1];
  function attacksOf(fb) { // fb: pieces of the attacking side positive, that side moving "up"
    const cnt = new Uint8Array(90), mn = new Uint8Array(90).fill(99);
    const hit = (t, p) => { cnt[t]++; if (VALUE_CLASS[p] < mn[t]) mn[t] = VALUE_CLASS[p]; };
    for (let s = 0; s < 90; s++) {
      const p = fb[s];
      if (p <= 0) continue;
      if (p === ROOK) { for (const ray of RAYS[s]) for (const t of ray) { hit(t, p); if (fb[t]) break; } }
      else if (p === CANNON) {
        for (const ray of RAYS[s]) {
          let scr = 0;
          for (const t of ray) { if (scr === 1) hit(t, p); if (fb[t]) { scr++; if (scr === 2) break; } }
        }
      } else if (p === HORSE) { for (const [t, leg] of HORSE_MOVES[s]) if (!fb[leg]) hit(t, p); }
      else if (p === ELEPHANT) { for (const [t, eye] of ELE_MOVES[0][s]) if (!fb[eye]) hit(t, p); }
      else if (p === ADVISOR) { for (const t of ADV_MOVES[0][s]) hit(t, p); }
      else if (p === KING) { for (const t of KING_MOVES[0][s]) hit(t, p); }
      else { for (const t of PAWN_MOVES[0][s]) hit(t, p); }
    }
    return { cnt, mn };
  }
  function attackFeatures(tokens) {
    const b = new Int8Array(90), fb2 = new Int8Array(90), out = new Uint8Array(360);
    for (let s = 0; s < 90; s++) b[s] = tokens[s] <= 7 ? tokens[s] : -(tokens[s] - 7);
    for (let s = 0; s < 90; s++) fb2[flipSq(s)] = -b[s];
    const us = attacksOf(b), th = attacksOf(fb2);
    for (let s = 0; s < 90; s++) {
      const fs = flipSq(s);
      out[s * 4] = Math.min(us.cnt[s], 3);
      out[s * 4 + 1] = Math.min(th.cnt[fs], 3);
      out[s * 4 + 2] = us.mn[s] === 99 ? 0 : us.mn[s];
      out[s * 4 + 3] = th.mn[fs] === 99 ? 0 : th.mn[fs];
    }
    return out;
  }

  // ---- network ------------------------------------------------------------
  function f16(h) {
    const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e === 0) return s * Math.pow(2, -14) * (m / 1024);
    if (e === 31) return m ? NaN : s * Infinity;
    return s * Math.pow(2, e - 15) * (1 + m / 1024);
  }
  function erf(x) { // Abramowitz-Stegun 7.1.26 (|err| < 1.5e-7)
    const t = 1 / (1 + 0.3275911 * Math.abs(x));
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return x >= 0 ? y : -y;
  }
  const gelu = (x) => 0.5 * x * (1 + erf(x / Math.SQRT2));

  class Net {
    constructor(buffer) {
      const dv = new DataView(buffer);
      const magic = String.fromCharCode(...new Uint8Array(buffer, 0, 4));
      if (magic !== 'XQZ1') throw new Error('bad weights file');
      const hlen = dv.getUint32(4, true);
      const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, hlen)));
      const base = 8 + hlen;
      this.cfg = header.config;
      this.T = {};
      let n = 0;
      for (const t of header.tensors) {
        const size = t.shape.reduce((a, b) => a * b, 1), arr = new Float32Array(size);
        n += size;
        if (t.dtype === 'f16') {
          const u16 = new Uint16Array(buffer.slice(base + t.offset, base + t.offset + 2 * size));
          for (let i = 0; i < size; i++) arr[i] = f16(u16[i]);
        } else {
          const rows = t.shape[0], cols = size / rows;
          const q = new Int8Array(buffer, base + t.offset, size);
          const sc = new Float32Array(buffer.slice(base + t.scale_offset, base + t.scale_offset + 4 * rows));
          for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) arr[r * cols + c] = q[r * cols + c] * sc[r];
        }
        this.T[t.name] = arr;
      }
      this.nParams = n;
      this.bytes = buffer.byteLength;
      // static attention bias per layer and head: learned 2-D relative-position table (+ optional absolute bias)
      const relIdx = new Int32Array(8100);
      for (let i = 0; i < 90; i++) for (let j = 0; j < 90; j++) {
        relIdx[i * 90 + j] = (Math.floor(j / 9) - Math.floor(i / 9) + 9) * 17 + ((j % 9) - (i % 9) + 8);
      }
      this.bias = [];
      for (let l = 0; l < this.cfg.n_layers; l++) {
        const rel = this.T['blocks.' + l + '.rel'], H = this.cfg.n_heads, B = new Float32Array(H * 8100), ab = this.T['abs_bias'];
        for (let h = 0; h < H; h++) for (let ij = 0; ij < 8100; ij++) B[h * 8100 + ij] = rel[h * 323 + relIdx[ij]] + (ab ? ab[h * 8100 + ij] : 0);
        this.bias.push(B);
      }
    }
    static async fromUrl(url, onProgress) {
      const res = await fetch(url);
      if (!res.ok) throw new Error('could not load ' + url);
      const total = +res.headers.get('Content-Length') || 0;
      if (!res.body || !onProgress) return new Net(await res.arrayBuffer());
      const reader = res.body.getReader(), chunks = [];
      let got = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value); got += value.length; onProgress(got, total);
      }
      const buf = new Uint8Array(got);
      let o = 0;
      for (const c of chunks) { buf.set(c, o); o += c.length; }
      return new Net(buf.buffer);
    }
    static linear(x, n, din, W, b, dout) {
      // y = x W^T + b, register-blocked 4 rows x 4 outputs: 8 loads feed 16 multiply-adds per step
      const y = new Float32Array(n * dout), n4 = n & ~3, o4 = dout & ~3;
      let i = 0;
      for (; i < n4; i += 4) {
        const x0 = i * din, x1 = x0 + din, x2 = x1 + din, x3 = x2 + din;
        let o = 0;
        for (; o < o4; o += 4) {
          const w0 = o * din, w1 = w0 + din, w2 = w1 + din, w3 = w2 + din;
          let a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0, c0 = 0, c1 = 0, c2 = 0, c3 = 0, d0 = 0, d1 = 0, d2 = 0, d3 = 0;
          for (let k = 0; k < din; k++) {
            const u0 = W[w0 + k], u1 = W[w1 + k], u2 = W[w2 + k], u3 = W[w3 + k];
            let p = x[x0 + k]; a0 += p * u0; a1 += p * u1; a2 += p * u2; a3 += p * u3;
            p = x[x1 + k]; b0 += p * u0; b1 += p * u1; b2 += p * u2; b3 += p * u3;
            p = x[x2 + k]; c0 += p * u0; c1 += p * u1; c2 += p * u2; c3 += p * u3;
            p = x[x3 + k]; d0 += p * u0; d1 += p * u1; d2 += p * u2; d3 += p * u3;
          }
          const e0 = b ? b[o] : 0, e1 = b ? b[o + 1] : 0, e2 = b ? b[o + 2] : 0, e3 = b ? b[o + 3] : 0;
          let yo = i * dout + o;
          y[yo] = a0 + e0; y[yo + 1] = a1 + e1; y[yo + 2] = a2 + e2; y[yo + 3] = a3 + e3; yo += dout;
          y[yo] = b0 + e0; y[yo + 1] = b1 + e1; y[yo + 2] = b2 + e2; y[yo + 3] = b3 + e3; yo += dout;
          y[yo] = c0 + e0; y[yo + 1] = c1 + e1; y[yo + 2] = c2 + e2; y[yo + 3] = c3 + e3; yo += dout;
          y[yo] = d0 + e0; y[yo + 1] = d1 + e1; y[yo + 2] = d2 + e2; y[yo + 3] = d3 + e3;
        }
        for (; o < dout; o++) Net.dotRows(x, i, 4, din, W, o, b, y, dout);
      }
      for (; i < n; i++) for (let o = 0; o < dout; o++) Net.dotRows(x, i, 1, din, W, o, b, y, dout);
      return y;
    }
    static dotRows(x, i, rows, din, W, o, b, y, dout) {
      for (let r = i; r < i + rows; r++) {
        let s = 0;
        for (let k = 0; k < din; k++) s += x[r * din + k] * W[o * din + k];
        y[r * dout + o] = s + (b ? b[o] : 0);
      }
    }
    static rms(x, n, d, w) {
      const y = new Float32Array(n * d), eps = 1.1920929e-7;
      for (let i = 0; i < n; i++) {
        let ss = 0;
        for (let k = 0; k < d; k++) ss += x[i * d + k] * x[i * d + k];
        const r = 1 / Math.sqrt(ss / d + eps);
        for (let k = 0; k < d; k++) y[i * d + k] = x[i * d + k] * r * w[k];
      }
      return y;
    }
    forward(tokens) {
      const c = this.cfg, T = this.T, d = c.d_model, H = c.n_heads, hd = d / H, N = 90;
      let x = new Float32Array(N * d);
      for (let s = 0; s < N; s++) for (let k = 0; k < d; k++) x[s * d + k] = T['tok.weight'][tokens[s] * d + k] + T['pos'][s * d + k];
      if (c.attack_feats) {
        const fe = attackFeatures(tokens), E = T['feat.weight'], off = [0, 4, 8, 14];
        for (let s = 0; s < N; s++) for (let j = 0; j < 4; j++) {
          const row = (off[j] + fe[s * 4 + j]) * d;
          for (let k = 0; k < d; k++) x[s * d + k] += E[row + k];
        }
      }
      const scale = 1 / Math.sqrt(hd), qh = new Float32Array(N * hd), kh = new Float32Array(N * hd), vt = new Float32Array(hd * N);
      for (let l = 0; l < c.n_layers; l++) {
        const p = 'blocks.' + l + '.';
        const h = Net.rms(x, N, d, T[p + 'n1.weight']);
        const qkv = Net.linear(h, N, d, T[p + 'qkv.weight'], T[p + 'qkv.bias'], 3 * d);
        const o = new Float32Array(N * d), bias = this.bias[l];
        for (let hh = 0; hh < H; hh++) {
          for (let i = 0; i < N; i++) for (let k = 0; k < hd; k++) {
            const src = i * 3 * d + hh * hd + k;
            qh[i * hd + k] = qkv[src] * scale; kh[i * hd + k] = qkv[src + d]; vt[k * N + i] = qkv[src + 2 * d];
          }
          const sc = Net.linear(qh, N, hd, kh, null, N);  // (N x N) scores
          for (let i = 0; i < N; i++) {
            const ro = i * N, bo = hh * 8100 + ro;
            let mx = -Infinity;
            for (let j = 0; j < N; j++) { const v = sc[ro + j] + bias[bo + j]; sc[ro + j] = v; if (v > mx) mx = v; }
            let z = 0;
            for (let j = 0; j < N; j++) { const e = Math.exp(sc[ro + j] - mx); sc[ro + j] = e; z += e; }
            const iz = 1 / z;
            for (let j = 0; j < N; j++) sc[ro + j] *= iz;
          }
          const oh = Net.linear(sc, N, N, vt, null, hd);  // (N x hd)
          for (let i = 0; i < N; i++) for (let k = 0; k < hd; k++) o[i * d + hh * hd + k] = oh[i * hd + k];
        }
        const pr = Net.linear(o, N, d, T[p + 'proj.weight'], T[p + 'proj.bias'], d);
        for (let i = 0; i < N * d; i++) x[i] += pr[i];
        const h2 = Net.rms(x, N, d, T[p + 'n2.weight']);
        const dh = T[p + 'ff1.bias'].length;
        const f1 = Net.linear(h2, N, d, T[p + 'ff1.weight'], T[p + 'ff1.bias'], dh);
        let act, dact;
        if (c.swiglu) {
          dact = dh / 2; act = new Float32Array(N * dact);
          for (let i = 0; i < N; i++) for (let k = 0; k < dact; k++) {
            const g = f1[i * dh + k], u = f1[i * dh + dact + k];
            act[i * dact + k] = (g / (1 + Math.exp(-g))) * u;
          }
        } else { dact = dh; act = f1; for (let i = 0; i < act.length; i++) act[i] = gelu(act[i]); }
        const f2 = Net.linear(act, N, dact, T[p + 'ff2.weight'], T[p + 'ff2.bias'], d);
        for (let i = 0; i < N * d; i++) x[i] += f2[i];
      }
      x = Net.rms(x, N, d, T['nf.weight']);
      const dp = c.policy_dim;
      const q = Net.linear(x, N, d, T['pq.weight'], T['pq.bias'], dp);
      const k = Net.linear(x, N, d, T['pk.weight'], T['pk.bias'], dp);
      const logits = Net.linear(q, N, dp, k, null, N), ps = 1 / Math.sqrt(dp), pb = T['pbias'];  // from x to bilinear scores
      for (let i = 0; i < 8100; i++) logits[i] = logits[i] * ps + pb[i];
      const mean = new Float32Array(d);
      for (let i = 0; i < N; i++) for (let u = 0; u < d; u++) mean[u] += x[i * d + u] / N;
      const v1 = Net.linear(mean, 1, d, T['v1.weight'], T['v1.bias'], c.value_dim);
      for (let i = 0; i < v1.length; i++) v1[i] = gelu(v1[i]);
      const wdl = Net.linear(v1, 1, c.value_dim, T['v2.weight'], T['v2.bias'], 3);
      return { logits, wdl };
    }
    tokens(pos) {
      const t = new Int32Array(90);
      for (let s = 0; s < 90; s++) {
        const p = pos.side === BLACK ? -pos.board[flipSq(s)] : pos.board[s];
        t[s] = p > 0 ? p : (p < 0 ? 7 - p : 0);
      }
      return t;
    }
    /** One forward pass -> legal moves sorted by probability, plus win/draw/loss for the side to move. */
    analyse(pos) {
      const legal = pos.legalMoves();
      const { logits, wdl } = this.forward(this.tokens(pos));
      const norm = (m) => (pos.side === BLACK ? flipSq(Math.floor(m / 90)) * 90 + flipSq(m % 90) : m);
      const lg = legal.map((m) => logits[norm(m)]);
      const mx = Math.max(...lg);
      const ex = lg.map((v) => Math.exp(v - mx)), z = ex.reduce((a, b) => a + b, 0);
      const moves = legal.map((m, i) => ({ move: m, uci: moveToUci(m), p: ex[i] / z })).sort((a, b) => b.p - a.p);
      const wm = Math.max(...wdl), we = Array.from(wdl, (v) => Math.exp(v - wm)), wz = we.reduce((a, b) => a + b, 0);
      return { moves, wdl: we.map((v) => v / wz) };
    }
    /** The move the engine plays: top policy move, skipping repetitions when a reasonable alternative exists,
        never completing a repetition that loses by rule and never keeping up a perpetual check. */
    choose(pos, analysis) {
      const a = analysis || this.analyse(pos);
      const top = a.moves[0];
      for (const m of a.moves) { if (m.p < 0.1 * top.p) break; if (!pos.repeats(m.move)) return m; }
      for (const m of a.moves) { if (!pos.losesByRule(m.move) && !pos.continuesPerpetual(m.move)) return m; }
      for (const m of a.moves) { if (!pos.losesByRule(m.move)) return m; } // never walk into perpetual check
      return top;
    }
  }

  const api = { Position, Net, attackFeatures, START_FEN, RED, BLACK, moveToUci, uciToMove, sqName, KING, ADVISOR, ELEPHANT, HORSE, ROOK, CANNON, PAWN };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.Xiaozu = api;
})(typeof self !== 'undefined' ? self : this);
