/* 中国象棋规则（浏览器/Node 通用）——用于纯前端直连板子时的合法着法/胜负判定。
 * 棋盘：board[sq]，sq = rank*9 + file，rank0 = 红方底线；红大写 K A B N R C P，黑小写。
 * 着法：from*90 + to（与 UCI 坐标一致，如 h2e2）。
 */
(function (global) {
  "use strict";
  const FILES = "abcdefghi";
  const RED = 1, BLACK = -1;

  function isRed(ch) { return ch >= "A" && ch <= "Z"; }
  function colorOf(ch) { return isRed(ch) ? RED : BLACK; }
  function idx(r, f) { return r * 9 + f; }
  function inBoard(r, f) { return r >= 0 && r <= 9 && f >= 0 && f <= 8; }
  function inPalace(r, f, color) {
    if (f < 3 || f > 5) return false;
    return color === RED ? (r >= 0 && r <= 2) : (r >= 7 && r <= 9);
  }

  function parseFen(fen) {
    const parts = fen.trim().split(/\s+/);
    const rows = parts[0].split("/");
    if (rows.length !== 10) throw new Error("bad FEN: " + fen);
    const board = new Array(90).fill("");
    for (let i = 0; i < 10; i++) {
      const rank = 9 - i;
      let f = 0;
      for (const ch of rows[i]) {
        if (ch >= "0" && ch <= "9") { f += parseInt(ch, 10); continue; }
        board[idx(rank, f)] = ch;
        f++;
      }
    }
    const side = (parts[1] === "b" || parts[1] === "B") ? BLACK : RED;
    return {
      board,
      side,
      halfmove: parts.length > 4 ? parseInt(parts[4], 10) || 0 : 0,
      fullmove: parts.length > 5 ? parseInt(parts[5], 10) || 1 : 1,
    };
  }

  function boardRows(board) {
    const rows = [];
    for (let rank = 9; rank >= 0; rank--) {
      let row = "", empty = 0;
      for (let f = 0; f < 9; f++) {
        const ch = board[idx(rank, f)];
        if (!ch) { empty++; continue; }
        if (empty) { row += empty; empty = 0; }
        row += ch;
      }
      if (empty) row += empty;
      rows.push(row);
    }
    return rows;
  }

  function fenOf(st) {
    return boardRows(st.board).join("/") + " " + (st.side === RED ? "w" : "b") +
      " - - " + (st.halfmove || 0) + " " + (st.fullmove || 1);
  }

  function findKing(board, color) {
    const k = color === RED ? "K" : "k";
    for (let s = 0; s < 90; s++) if (board[s] === k) return s;
    return -1;
  }

  /* 该子所有伪合法目标（不检查己方被将） */
  function pseudoTargets(board, s) {
    const ch = board[s];
    if (!ch) return [];
    const color = colorOf(ch);
    const r = Math.floor(s / 9), f = s % 9;
    const out = [];
    const push = (nr, nf) => {
      if (!inBoard(nr, nf)) return false;
      const t = idx(nr, nf), q = board[t];
      if (q && colorOf(q) === color) return false;
      out.push(t);
      return !q;
    };

    switch (ch.toUpperCase()) {
      case "K": {
        for (const [dr, df] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          const nr = r + dr, nf = f + df;
          if (inPalace(nr, nf, color)) push(nr, nf);
        }
        // 飞将：同列无子相望可吃对方将
        const ek = color === RED ? "k" : "K";
        let er = -1;
        for (let rr = 0; rr < 10; rr++) if (board[idx(rr, f)] === ek) er = rr;
        if (er >= 0) {
          let clear = true;
          for (let rr = Math.min(r, er) + 1; rr < Math.max(r, er); rr++)
            if (board[idx(rr, f)]) { clear = false; break; }
          if (clear) out.push(idx(er, f));
        }
        break;
      }
      case "A": {
        for (const [dr, df] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) {
          const nr = r + dr, nf = f + df;
          if (inPalace(nr, nf, color)) push(nr, nf);
        }
        break;
      }
      case "B": {
        for (const [dr, df] of [[2, 2], [2, -2], [-2, 2], [-2, -2]]) {
          const nr = r + dr, nf = f + df;
          if (!inBoard(nr, nf)) continue;
          if (color === RED && nr > 4) continue;
          if (color === BLACK && nr < 5) continue;
          if (board[idx(r + dr / 2, f + df / 2)]) continue; // 塞象眼
          push(nr, nf);
        }
        break;
      }
      case "N": {
        const mv = [[2, 1, 1, 0], [2, -1, 1, 0], [-2, 1, -1, 0], [-2, -1, -1, 0],
                    [1, 2, 0, 1], [1, -2, 0, -1], [-1, 2, 0, 1], [-1, -2, 0, -1]];
        for (const [dr, df, lr, lf] of mv) {
          if (!inBoard(r + dr, f + df)) continue;
          if (board[idx(r + lr, f + lf)]) continue; // 蹩马腿
          push(r + dr, f + df);
        }
        break;
      }
      case "R": {
        for (const [dr, df] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          let nr = r + dr, nf = f + df;
          while (inBoard(nr, nf)) {
            const t = idx(nr, nf), q = board[t];
            if (!q) { out.push(t); nr += dr; nf += df; continue; }
            if (colorOf(q) !== color) out.push(t);
            break;
          }
        }
        break;
      }
      case "C": {
        for (const [dr, df] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          let nr = r + dr, nf = f + df, screen = false;
          while (inBoard(nr, nf)) {
            const t = idx(nr, nf), q = board[t];
            if (!screen) {
              if (!q) { out.push(t); nr += dr; nf += df; continue; }
              screen = true; nr += dr; nf += df; continue;
            }
            if (q) { if (colorOf(q) !== color) out.push(t); break; }
            nr += dr; nf += df;
          }
        }
        break;
      }
      case "P": {
        const dr = color === RED ? 1 : -1;
        push(r + dr, f);
        const crossed = color === RED ? r >= 5 : r <= 4;
        if (crossed) { push(r, f - 1); push(r, f + 1); }
        break;
      }
    }
    return out;
  }

  function isAttacked(board, sq, byColor) {
    for (let s = 0; s < 90; s++) {
      const ch = board[s];
      if (!ch || colorOf(ch) !== byColor) continue;
      const ts = pseudoTargets(board, s);
      if (ts.indexOf(sq) >= 0) return true;
    }
    return false;
  }

  function inCheck(st, color) {
    const k = findKing(st.board, color);
    if (k < 0) return false;
    return isAttacked(st.board, k, -color);
  }

  function moveToUci(m) {
    const from = Math.floor(m / 90), to = m % 90;
    return FILES[from % 9] + Math.floor(from / 9) + FILES[to % 9] + Math.floor(to / 9);
  }
  function uciToMove(u) {
    const from = idx(parseInt(u[1], 10), FILES.indexOf(u[0]));
    const to = idx(parseInt(u[3], 10), FILES.indexOf(u[2]));
    return from * 90 + to;
  }

  function legalMoves(st) {
    const board = st.board, side = st.side, res = [];
    for (let s = 0; s < 90; s++) {
      const ch = board[s];
      if (!ch || colorOf(ch) !== side) continue;
      for (const t of pseudoTargets(board, s)) {
        const cap = board[t];
        board[t] = ch; board[s] = "";
        const k = findKing(board, side);
        const ok = k >= 0 ? !isAttacked(board, k, -side) : false;
        board[s] = ch; board[t] = cap || "";
        if (ok) res.push(s * 90 + t);
      }
    }
    return res;
  }

  function applyMove(st, m) {
    const from = Math.floor(m / 90), to = m % 90;
    const board = st.board;
    const ch = board[from];
    const cap = board[to];
    board[to] = ch;
    board[from] = "";
    const wasPawn = ch.toUpperCase() === "P";
    st.halfmove = (cap || wasPawn) ? 0 : (st.halfmove || 0) + 1;
    if (st.side === BLACK) st.fullmove = (st.fullmove || 1) + 1;
    st.side = -st.side;
    return st;
  }

  function undoMove(st, m) {
    // 用于悔棋：需要调用方先记录被吃子；这里简单由调用方 clone 实现即可
  }

  function cloneState(st) {
    return { board: st.board.slice(), side: st.side, halfmove: st.halfmove, fullmove: st.fullmove };
  }

  /* 对局结果：无合法着法→被将死/困毙（负）；60 回合；子力不足；三次重复由调用方用 posKey 维护 */
  function outcome(st) {
    const legal = legalMoves(st);
    if (!legal.length) return { winner: st.side === RED ? "black" : "red", reason: inCheck(st, st.side) ? "checkmate" : "stalemate" };
    if ((st.halfmove || 0) >= 120) return { winner: "draw", reason: "60-move rule" };
    // 子力不足：双方只剩将/士/象
    let heavy = false;
    for (let s = 0; s < 90; s++) {
      const c = (st.board[s] || "").toUpperCase();
      if (c === "R" || c === "C" || c === "N" || c === "P") { heavy = true; break; }
    }
    if (!heavy) return { winner: "draw", reason: "insufficient material" };
    return null;
  }

  function posKey(st) {  // 只含局面 + 行棋方，用于重复局面
    return boardRows(st.board).join("/") + " " + (st.side === RED ? "w" : "b");
  }

  const api = {
    RED, BLACK, FILES, parseFen, fenOf, boardRows, legalMoves, applyMove,
    cloneState, inCheck, outcome, posKey, uciToMove, moveToUci, pseudoTargets, isAttacked
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else global.XQRules = api;
})(typeof window !== "undefined" ? window : globalThis);
