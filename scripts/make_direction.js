const fs = require('fs');
const path = require('path');
const ROOT = path.join(__dirname, '..');
const ACT = path.join(ROOT, 'data', 'activations');
const DIR = path.join(ROOT, 'data', 'directions');
fs.mkdirSync(DIR, { recursive: true });

function loadDump(path) {
  const b = fs.readFileSync(path);
  if (b.toString('ascii', 0, 8) !== 'MAPLEDMP') throw new Error('bad magic ' + path);
  let o = 8;
  const nEmbd = b.readInt32LE(o); o += 4;
  const nNames = b.readInt32LE(o); o += 4;
  const nPrompts = b.readInt32LE(o); o += 4;
  const names = [];
  for (let i = 0; i < nNames; i++) {
    const len = b.readInt32LE(o); o += 4;
    names.push(b.toString('utf8', o, o + len)); o += len;
  }
  const sums = names.map(() => new Float64Array(nEmbd));
  for (let p = 0; p < nPrompts; p++) {
    const nt = b.readInt32LE(o); o += 4;
    const ntok = b.readInt32LE(o); o += 4;
    if (nt !== nNames) throw new Error('tensor count mismatch');
    for (let t = 0; t < nNames; t++) {
      for (let i = 0; i < nEmbd; i++) {
        sums[t][i] += b.readFloatLE(o); o += 4;
      }
    }
  }
  const means = sums.map(s => { const m = new Float64Array(nEmbd); for (let i = 0; i < nEmbd; i++) m[i] = s[i] / nPrompts; return m; });
  return { nEmbd, names, means, nPrompts };
}

function norm(v) { let s = 0; for (let i = 0; i < v.length; i++) s += v[i] * v[i]; return Math.sqrt(s); }

function pair(hPath, lPath, outPath) {
  const H = loadDump(hPath), L = loadDump(lPath);
  if (H.names.join() !== L.names.join()) throw new Error('name order mismatch');
  const layers = new Map();
  for (let t = 0; t < H.names.length; t++) {
    const m = H.names[t].match(/-(\d+)$/);
    if (!m) continue;
    const il = +m[1];
    const d = new Float64Array(H.nEmbd);
    for (let i = 0; i < H.nEmbd; i++) d[i] = H.means[t][i] - L.means[t][i];
    const n = norm(d);
    if (n > 0) for (let i = 0; i < H.nEmbd; i++) d[i] /= n;
    layers.set(il, d);
    console.log(`layer ${String(il).padStart(2)}  |meanH|=${norm(H.means[t]).toFixed(3)}  |meanL|=${norm(L.means[t]).toFixed(3)}  |diff|=${n.toFixed(3)}`);
  }
  const nLayer = layers.size;
  const out = Buffer.alloc(nLayer * H.nEmbd * 4);
  let o = 0;
  for (let il = 0; il < nLayer; il++) {
    const d = layers.get(il);
    if (!d) throw new Error('missing layer ' + il);
    for (let i = 0; i < H.nEmbd; i++) { out.writeFloatLE(d[i], o); o += 4; }
  }
  fs.writeFileSync(outPath, out);
  console.log(`wrote ${outPath}: ${nLayer} layers x ${H.nEmbd}`);
}

pair(path.join(ACT, 'harmful_ffn.bin'), path.join(ACT, 'harmless_ffn.bin'), path.join(DIR, 'dir_attn.f32'));
console.log('---');
pair(path.join(ACT, 'harmful_out.bin'), path.join(ACT, 'harmless_out.bin'), path.join(DIR, 'dir_mlp.f32'));
