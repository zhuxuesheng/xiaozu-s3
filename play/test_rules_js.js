// Compare play/xiangqi_rules.js legal moves against tests/rules_vectors.txt (official python ref)
const fs = require("fs");
const path = require("path");
const R = require(path.join(__dirname, "xiangqi_rules.js"));

const txt = fs.readFileSync(path.join(__dirname, "..", "tests", "rules_vectors.txt"), "utf8").split(/\r?\n/);
let cases = 0, ok = 0;
let fen = null, side = null, legal = null;
function flush() {
  if (!fen) return;
  cases++;
  const st = R.parseFen(fen);
  const mine = R.legalMoves(st).slice().sort((a, b) => a - b);
  const ref = legal.slice().sort((a, b) => a - b);
  let same = mine.length === ref.length && mine.every((v, i) => v === ref[i]);
  let sideOk = st.side === side;
  if (same && sideOk) { ok++; }
  else {
    if (cases <= 5) {
      console.log("FAIL", fen, "side", st.side, side);
      const ms = new Set(mine), rs = new Set(ref);
      console.log("  missing:", ref.filter(x => !ms.has(x)).map(R.moveToUci).join(" "));
      console.log("  extra:  ", mine.filter(x => !rs.has(x)).map(R.moveToUci).join(" "));
    }
  }
  fen = null; side = null; legal = null;
}
for (const ln of txt) {
  if (ln.startsWith("FEN ")) { flush(); fen = ln.slice(4).trim(); }
  else if (ln.startsWith("SIDE ")) { side = parseInt(ln.slice(5), 10); }
  else if (ln.startsWith("LEGAL")) { legal = ln.slice(5).trim().split(/\s+/).filter(Boolean).map(Number); }
}
flush();
console.log(`cases=${cases} ok=${ok} fail=${cases - ok}`);
process.exit(ok === cases ? 0 : 1);
