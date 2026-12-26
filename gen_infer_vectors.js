/* Generate golden inference vectors from the official xiaozu.js (float dequant of XQZ1 int8/f16).
 * Reads the same FENs as tests/rules_vectors.txt and emits tests/infer_vectors.txt:
 *   for each position: FEN, TOKENS (recomputed by JS), FEATS, POLICY (8100 floats), WDL (3 floats),
 *   BEST UCI move (from choose()).
 */
const fs = require('fs');
const path = require('path');
const XZ = require('./ref/xiaozu.js');

const DIR = __dirname;
const vec = fs.readFileSync(path.join(DIR, 'tests', 'rules_vectors.txt'), 'utf8').split('\n');
const bin = fs.readFileSync(path.join(DIR, 'weights', 'xiaozu-l.bin'));
const net = new XZ.Net(bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));

const out = [];
let n = 0;
for (let i = 0; i < vec.length; i++) {
  if (!vec[i].startsWith('---')) continue;
  const fen = vec[i + 1].slice(4).trim();
  const pos = new XZ.Position(fen);
  const tok = net.tokens(pos);
  const feats = XZ.attackFeatures(tok);
  const { logits, wdl } = net.forward(tok);
  const analysis = net.analyse(pos);
  const best = net.choose(pos, analysis);
  const bestUci = XZ.moveToUci(best.move);
  const lines = [
    '--- ' + vec[i].slice(4).trim(),
    'FEN ' + fen,
    'TOKENS ' + Array.from(tok).join(' '),
    'FEATS ' + Array.from(feats).join(' '),
    'POLICY ' + Array.from(logits).map(v => v.toFixed(6)).join(' '),
    'WDL ' + Array.from(wdl).map(v => v.toFixed(6)).join(' '),
    'BEST ' + bestUci
  ];
  out.push(lines.join('\n'));
  n++;
}
fs.writeFileSync(path.join(DIR, 'tests', 'infer_vectors.txt'), out.join('\n') + '\n');
console.log('wrote', n, 'inference vectors; config =', JSON.stringify(net.cfg));
