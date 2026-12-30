// Score an arbitrary per-(module, layer) bake schedule against the histograms
// saved by layer_profile.js (results/layer_hists.bin). Read-only.
//
//   node scripts/schedule_eval.js data/schedules/<name>.json
//   node scripts/schedule_eval.js --preset uniform0.25
//
// Schedule JSON: { "name": "...", "attn": [24 numbers], "ffn": [24 numbers] }
const fs = require('fs');
const path = require('path');
const ROOT = path.join(__dirname, '..');

const UBINS = 12001, UMIN = -24, USTEP = 250, N_LAYER = 24, NARR = 3 * UBINS;

function lround(x) { return x >= 0 ? Math.floor(x + 0.5) : Math.ceil(x - 0.5); }

function loadHists() {
  const b = fs.readFileSync(path.join(ROOT, 'results', 'layer_hists.bin'));
  let o = 0;
  const nLayer = b.readUInt32LE(o); o += 4;
  if (nLayer !== N_LAYER) throw new Error('layer count ' + nLayer);
  const H = { attn: [], ffn: [] };
  for (const mod of ['attn', 'ffn']) for (let il = 0; il < N_LAYER; il++) {
    const weights = b.readUInt32LE(o); o += 4;
    const arrs = [];
    for (let a = 0; a < 3; a++) {
      const f = new Float32Array(NARR);
      for (let k = 0; k < NARR; k++) { f[k] = b.readFloatLE(o); o += 4; }
      arrs.push(f);
    }
    H[mod].push({ weights, cnt: arrs[0], sd2: arrs[1], su2d2: arrs[2] });
  }
  return H;
}

function evalOne(h, s) {
  let flips = 0, dbl = 0, eAct = 0, eIdeal = 0;
  if (s > 0) {
    for (let cls = 0; cls < 3; cls++) {
      const trit = cls - 1;
      for (let bi = 0; bi < UBINS; bi++) {
        const k = cls * UBINS + bi;
        const c = h.cnt[k]; if (c === 0) continue;
        const u = UMIN + bi / USTEP;
        const nt = Math.max(-1, Math.min(1, lround(trit + s * u)));
        eIdeal += s * s * h.su2d2[k];
        if (nt !== trit) { const dx = nt - trit; flips += c; eAct += dx * dx * h.sd2[k]; if (Math.abs(dx) === 2) dbl += c; }
      }
    }
  }
  return { flips, dbl, eAct, eIdeal, keep: eIdeal > 0 ? 100 * eAct / eIdeal : 0 };
}

const arg = process.argv[2];
if (!arg) { console.error('usage: node scripts/schedule_eval.js <schedule.json | --preset uniform0.25>'); process.exit(1); }
let sched;
if (arg === '--preset') {
  const v = Number(process.argv[3]);
  if (!(v >= 0)) throw new Error('bad preset ' + process.argv[3]);
  sched = { name: `uniform${v}`, attn: Array(N_LAYER).fill(v), ffn: Array(N_LAYER).fill(v) };
} else {
  if (!fs.existsSync(arg)) throw new Error('no such schedule: ' + arg);
  sched = JSON.parse(fs.readFileSync(arg, 'utf8'));
}
for (const m of ['attn', 'ffn']) {
  if (!Array.isArray(sched[m]) || sched[m].length !== N_LAYER || sched[m].some(x => !(x >= 0))) throw new Error(`bad schedule.${m}`);
}
const name = sched.name || path.basename(arg, '.json');
const H = loadHists();

let tW = 0, tF = 0, tD = 0, tEA = 0, tEI = 0;
const rows = ['module,layer,s,weights,flips,flip_pct,dbl,dbl_pct,keep_pct'];
console.log(`schedule: ${name}`);
console.log('layer |  attn: s     flip%   dbl%   keep% |  ffn: s     flip%   dbl%   keep%');
for (let il = 0; il < N_LAYER; il++) {
  let line = String(il).padStart(5);
  for (const mod of ['attn', 'ffn']) {
    const h = H[mod][il], s = sched[mod][il];
    const r = evalOne(h, s);
    tW += h.weights; tF += r.flips; tD += r.dbl; tEA += r.eAct; tEI += r.eIdeal;
    rows.push([mod, il, s, h.weights, r.flips, (100 * r.flips / h.weights).toFixed(3), r.dbl, (100 * r.dbl / h.weights).toFixed(3), r.keep.toFixed(1)].join(','));
    line += ` | ${s.toFixed(3).padStart(6)} ${(100 * r.flips / h.weights).toFixed(2).padStart(6)}% ${(100 * r.dbl / h.weights).toFixed(2).padStart(5)}% ${r.keep.toFixed(0).padStart(5)}%`;
  }
  console.log(line);
}
const keep = tEI > 0 ? 100 * tEA / tEI : 0;
console.log(`\nTOTAL  flips=${tF}  flip%=${(100 * tF / tW).toFixed(3)}  dbl=${tD}  dbl%=${(100 * tD / tW).toFixed(3)}  keep%=${keep.toFixed(1)}`);
const out = path.join(ROOT, 'results', `schedule_${name}.csv`);
fs.writeFileSync(out, rows.join('\n') + '\n');
console.log('wrote ' + out);