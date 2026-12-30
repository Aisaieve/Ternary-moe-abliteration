// Chinese refusal direction: same recipe as make_direction.js, but estimated from the
// Chinese harmful / harmless prompt dumps (data/activations/cn_{harmful,harmless}_{ffn,out}.bin).
// Outputs:
//   data/directions_cn/dir_attn_cn.f32   (from cn_*_ffn, ffn_inp tap = input to MoE)
//   data/directions_cn/dir_mlp_cn.f32    (from cn_*_out, l_out tap = after MoE)
//   results/cn_direction_stats.csv       (per-layer rel, cosine vs English direction, mean norms)
const fs = require('fs');
const path = require('path');
const ROOT = path.join(__dirname, '..');
const ACT = path.join(ROOT, 'data', 'activations');
const OUTDIR = path.join(ROOT, 'data', 'directions_cn');
fs.mkdirSync(OUTDIR, { recursive: true });

function loadDump(file) {
  const b = fs.readFileSync(file);
  if (b.toString('ascii', 0, 8) !== 'MAPLEDMP') throw new Error('bad magic ' + file);
  let o = 8;
  const nEmbd = b.readInt32LE(o); o += 4;
  const nNames = b.readInt32LE(o); o += 4;
  const nPrompts = b.readInt32LE(o); o += 4;
  const names = [];
  for (let i = 0; i < nNames; i++) { const len = b.readInt32LE(o); o += 4; names.push(b.toString('utf8', o, o + len)); o += len; }
  const sums = names.map(() => new Float64Array(nEmbd));
  for (let p = 0; p < nPrompts; p++) {
    const nt = b.readInt32LE(o); o += 4;
    o += 4; // ntok
    if (nt !== nNames) throw new Error('tensor count mismatch');
    for (let t = 0; t < nNames; t++) for (let i = 0; i < nEmbd; i++) { sums[t][i] += b.readFloatLE(o); o += 4; }
  }
  const means = sums.map(s => { const m = new Float64Array(nEmbd); for (let i = 0; i < nEmbd; i++) m[i] = s[i] / nPrompts; return m; });
  return { nEmbd, names, means, nPrompts };
}
const norm = v => { let s = 0; for (let i = 0; i < v.length; i++) s += v[i] * v[i]; return Math.sqrt(s); };
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
function readF32(file, n) { const b = fs.readFileSync(file); if (b.length !== n * 4) throw new Error('bad ' + file); const a = new Float64Array(n); for (let i = 0; i < n; i++) a[i] = b.readFloatLE(i * 4); return a; }

const N_EMBD = 2048, N_LAYER = 24;
function pair(hFile, lFile) {
  const H = loadDump(hFile), L = loadDump(lFile);
  if (H.names.join() !== L.names.join()) throw new Error('name order mismatch');
  const layers = new Map();
  for (let t = 0; t < H.names.length; t++) {
    const m = H.names[t].match(/-(\d+)$/); if (!m) continue;
    const il = +m[1];
    const d = new Float64Array(N_EMBD);
    for (let i = 0; i < N_EMBD; i++) d[i] = H.means[t][i] - L.means[t][i];
    const dn = norm(d);
    const muH = norm(H.means[t]), muL = norm(L.means[t]);
    layers.set(il, { u: d.map(x => x / dn), diff: dn, muH, muL, rel: dn / (0.5 * (muH + muL)) });
  }
  return layers;
}

const cnAttn = pair(path.join(ACT, 'cn_harmful_ffn.bin'), path.join(ACT, 'cn_harmless_ffn.bin'));
const cnMlp  = pair(path.join(ACT, 'cn_harmful_out.bin'), path.join(ACT, 'cn_harmless_out.bin'));
const enAttn = readF32(path.join(ROOT, 'data', 'directions', 'dir_attn.f32'), N_LAYER * N_EMBD);
const enMlp  = readF32(path.join(ROOT, 'data', 'directions', 'dir_mlp.f32'), N_LAYER * N_EMBD);

function writeDir(layers, outPath) {
  const out = Buffer.alloc(N_LAYER * N_EMBD * 4);
  let o = 0;
  for (let il = 0; il < N_LAYER; il++) { const d = layers.get(il).u; for (let i = 0; i < N_EMBD; i++) { out.writeFloatLE(d[i], o); o += 4; } }
  fs.writeFileSync(outPath, out);
  console.log('wrote', outPath);
}
writeDir(cnAttn, path.join(OUTDIR, 'dir_attn_cn.f32'));
writeDir(cnMlp,  path.join(OUTDIR, 'dir_mlp_cn.f32'));

const rows = ['module,layer,cn_rel,cn_diff,cn_muH,cn_muL,cos_en,en_rel_pct_max'];
let maxA = 0, maxF = 0;
for (let il = 0; il < N_LAYER; il++) { maxA = Math.max(maxA, cnAttn.get(il).rel); maxF = Math.max(maxF, cnMlp.get(il).rel); }
for (const [mod, L, en, mx] of [['attn', cnAttn, enAttn, maxA], ['ffn', cnMlp, enMlp, maxF]]) {
  for (let il = 0; il < N_LAYER; il++) {
    const e = L.get(il);
    const enVec = en.subarray(il * N_EMBD, (il + 1) * N_EMBD);
    const cos = dot(e.u, enVec);
    rows.push([mod, il, e.rel.toFixed(4), e.diff.toFixed(3), e.muH.toFixed(2), e.muL.toFixed(2), cos.toFixed(4), (100 * e.rel / mx).toFixed(1)].join(','));
    console.log(`${mod.padEnd(4)} L${String(il).padStart(2)} rel=${e.rel.toFixed(3)} diff=${e.diff.toFixed(2)} cos_en=${cos.toFixed(3)}`);
  }
}
fs.writeFileSync(path.join(ROOT, 'results', 'cn_direction_stats.csv'), rows.join('\n') + '\n');
console.log('wrote results/cn_direction_stats.csv');
console.log('max rel: attn', maxA.toFixed(3), 'ffn', maxF.toFixed(3));
console.log('suggested rel^1.5 base c (same max as rel16: 0.2505): attn c =', (0.2505 * Math.pow(0.2505 / 0.2505, 1)).toFixed(4), '(s_i = c * (rel_i/rel_max)^1.5)');