// Per-layer / per-module profile of the bake: where does the delta land, and
// how strongly? Read-only; never modifies a model file.
//
// For every (module, layer) pair:
//   - bake statistics at several scales: flip%, saturated (2-unit) flip%, retained delta energy
//   - RMS of the continuous trit-unit delta  u = B*A/d
//   - activation signal from the 40+40 dumps: ||muH-muL||, relative and variance-normalised
//
// Output: results/layer_profile.csv
const fs = require('fs');
const path = require('path');
const ROOT = path.join(__dirname, '..');

const MODEL = process.env.MAPLE_GGUF || path.join(ROOT, 'models', 'maple-preview-TQ1_0-head-Q8_0.gguf');
const LORA = process.env.MAPLE_LORA || path.join(ROOT, 'adapters', 'maple-abliterated-lora.gguf');
const OUT = process.env.PROFILE_OUT || path.join(ROOT, 'results', 'layer_profile.csv');
const SCALES = [0.15, 0.20, 0.25, 0.30];

const N_LAYER = 24, N_EMBD = 2048;

// ---------------- activation dumps ----------------
function loadAct(file) {
  const b = fs.readFileSync(file);
  if (b.toString('ascii', 0, 8) !== 'MAPLEDMP') throw new Error('bad magic ' + file);
  let o = 8;
  const nEmbd = b.readInt32LE(o); o += 4;
  const nNames = b.readInt32LE(o); o += 4;
  const nPrompts = b.readInt32LE(o); o += 4;
  const names = [];
  for (let i = 0; i < nNames; i++) { const len = b.readInt32LE(o); o += 4; names.push(b.toString('utf8', o, o + len)); o += len; }
  const sum = names.map(() => new Float64Array(nEmbd));
  const sq = names.map(() => new Float64Array(nEmbd));
  const normSum = new Float64Array(nNames);
  for (let p = 0; p < nPrompts; p++) {
    const nt = b.readInt32LE(o); o += 4;
    o += 4; // ntok
    if (nt !== nNames) throw new Error('tensor count mismatch');
    for (let t = 0; t < nNames; t++) {
      let n2 = 0;
      for (let i = 0; i < nEmbd; i++) {
        const v = b.readFloatLE(o); o += 4;
        sum[t][i] += v; sq[t][i] += v * v; n2 += v * v;
      }
      normSum[t] += Math.sqrt(n2);
    }
  }
  const means = sum.map(s => { const m = new Float64Array(nEmbd); for (let i = 0; i < nEmbd; i++) m[i] = s[i] / nPrompts; return m; });
  return { nEmbd, names, means, sq, nPrompts, normSum };
}
function layerOf(name) { const m = name.match(/-(\d+)$/); return m ? +m[1] : -1; }
function signal(H, L) {
  const out = new Map(); // layer -> stats
  for (let t = 0; t < H.names.length; t++) {
    const il = layerOf(H.names[t]);
    if (il < 0) continue;
    let diff2 = 0, h2 = 0, l2 = 0, vh = 0, vl = 0;
    for (let i = 0; i < H.nEmbd; i++) {
      const dh = H.means[t][i] - L.means[t][i];
      diff2 += dh * dh;
      h2 += H.means[t][i] ** 2; l2 += L.means[t][i] ** 2;
      // per-dimension variance across prompts: E[x^2] - E[x]^2
      vh += Math.max(0, H.sq[t][i] / H.nPrompts - H.means[t][i] ** 2);
      vl += Math.max(0, L.sq[t][i] / L.nPrompts - L.means[t][i] ** 2);
    }
    out.set(il, {
      diff: Math.sqrt(diff2),
      muH: Math.sqrt(h2), muL: Math.sqrt(l2),
      rel: Math.sqrt(diff2) / (0.5 * (Math.sqrt(h2) + Math.sqrt(l2))),
      dprime: Math.sqrt(diff2) / Math.sqrt(0.5 * (vh + vl)),
      normH: H.normSum[t] / H.nPrompts, normL: L.normSum[t] / L.nPrompts,
    });
  }
  return out;
}

const ACT = path.join(ROOT, 'data', 'activations');
const sigOut = signal(loadAct(path.join(ACT, 'harmful_out.bin')), loadAct(path.join(ACT, 'harmless_out.bin')));
const sigFfn = signal(loadAct(path.join(ACT, 'harmful_ffn.bin')), loadAct(path.join(ACT, 'harmless_ffn.bin')));

// ---------------- model + lora ----------------
const UBINS = 12001, UMIN = -24, USTEP = 250;
function parseHeader(buf) {
  let o = 0;
  const u32 = () => { const v = buf.readUInt32LE(o); o += 4; return v; };
  const u64 = () => { const v = Number(buf.readBigUInt64LE(o)); o += 8; return v; };
  const str = () => { const n = u64(); const s = buf.toString('utf8', o, o + n); o += n; return s; };
  const skip = t => { switch (t) { case 0: case 1: case 7: o += 1; break; case 2: case 3: o += 2; break; case 4: case 5: case 6: o += 4; break; case 8: { const n = u64(); o += n; break; } case 9: { const et = u32(); const n = u64(); for (let i = 0; i < n; i++) skip(et); break; } case 10: case 11: case 12: o += 8; break; default: throw new Error('kv type ' + t); } };
  o = 4; u32(); const nt = u64(), nk = u64();
  for (let i = 0; i < nk; i++) { str(); skip(u32()); }
  const tensors = new Map();
  for (let i = 0; i < nt; i++) { const name = str(); const nd = u32(); const dims = []; for (let d = 0; d < nd; d++) dims.push(u64()); const type = u32(); const off = u64(); tensors.set(name, { dims, type, off }); }
  return { tensors, dataStart: Math.ceil(o / 32) * 32 };
}
function half(h) { const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff; if (e === 0) return s * f * 2 ** -24; if (e === 31) return f ? NaN : s * Infinity; return s * (1 + f / 1024) * 2 ** (e - 15); }
function lround(x) { return x >= 0 ? Math.floor(x + 0.5) : Math.ceil(x - 0.5); }

const fdM = fs.openSync(MODEL, 'r');
const head = Buffer.alloc(64 * 1024 * 1024);
fs.readSync(fdM, head, 0, head.length, 0);
const M = parseHeader(head);
const TQ1_0 = 34;
for (const n of ['blk.0.attn_output.weight', 'blk.0.ffn_down_exps.weight', 'blk.23.attn_output.weight', 'blk.23.ffn_down_exps.weight']) {
  const t = M.tensors.get(n);
  if (!t) throw new Error('missing tensor ' + n);
  if (t.type !== TQ1_0) throw new Error(`${n} is ggml type ${t.type}, expected TQ1_0 (34)`);
}

const LB = fs.readFileSync(LORA);
let loraTensors = new Map(), loraDataStart = 0;
{
  const buf = LB; let o = 0;
  const u32 = () => { const v = buf.readUInt32LE(o); o += 4; return v; };
  const u64 = () => { const v = Number(buf.readBigUInt64LE(o)); o += 8; return v; };
  const str = () => { const n = u64(); const s = buf.toString('utf8', o, o + n); o += n; return s; };
  const skip = t => { switch (t) { case 0: case 1: case 7: o += 1; break; case 2: case 3: o += 2; break; case 4: case 5: case 6: o += 4; break; case 8: { const n = u64(); o += n; break; } case 9: { const et = u32(); const n = u64(); for (let i = 0; i < n; i++) skip(et); break; } case 10: case 11: case 12: o += 8; break; default: throw new Error('kv type ' + t); } };
  o = 4; u32(); const nt = u64(), nk = u64();
  for (let i = 0; i < nk; i++) { str(); skip(u32()); }
  for (let i = 0; i < nt; i++) { const nm = str(); const nd = u32(); const dims = []; for (let d = 0; d < nd; d++) dims.push(u64()); const type = u32(); const off = u64(); loraTensors.set(nm, { dims, type, off }); }
  loraDataStart = Math.ceil(o / 32) * 32;
}
function loraTensor(name) {
  const t = loraTensors.get(name); if (!t) throw new Error('missing ' + name);
  if (t.type !== 0 && t.type !== 1) throw new Error(name + ' is neither F32 nor F16');
  const n = t.dims.reduce((a, c) => a * c, 1);
  const a = new Float32Array(n);
  if (t.type === 0) { for (let i = 0; i < n; i++) a[i] = LB.readFloatLE(loraDataStart + t.off + i * 4); }
  else { for (let i = 0; i < n; i++) a[i] = half(LB.readUInt16LE(loraDataStart + t.off + i * 2)); }
  return a;
}

const POW3 = [1, 3, 9, 27, 81];
const trits = new Int8Array(256);
function decodeBlock(buf, bo) {
  for (let m = 0; m < 32; m++) { const q = buf[bo + m]; for (let n = 0; n < 5; n++) { const qq = (q * POW3[n]) & 0xff; trits[n * 32 + m] = ((qq * 3) >> 8) - 1; } }
  for (let m = 0; m < 16; m++) { const q = buf[bo + 32 + m]; for (let n = 0; n < 5; n++) { const qq = (q * POW3[n]) & 0xff; trits[160 + n * 16 + m] = ((qq * 3) >> 8) - 1; } }
  for (let j = 0; j < 4; j++) { const q = buf[bo + 48 + j]; for (let n = 0; n < 4; n++) { const qq = (q * POW3[n]) & 0xff; trits[240 + n * 4 + j] = ((qq * 3) >> 8) - 1; } }
  return half(buf.readUInt16LE(bo + 52));
}

function newHist() { return { cnt: new Float64Array(3 * UBINS), sd2: new Float64Array(3 * UBINS), su2d2: new Float64Array(3 * UBINS), weights: 0 }; }
function push(h, u, trit, d2) {
  let bi = lround((u - UMIN) * USTEP);
  if (bi < 0) bi = 0; else if (bi >= UBINS) bi = UBINS - 1;
  const k = (trit + 1) * UBINS + bi;
  h.cnt[k] += 1; h.sd2[k] += d2; h.su2d2[k] += u * u * d2;
}
function evalHist(h, s) {
  let flips = 0, dbl = 0, eAct = 0, eIdeal = 0;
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
  return { flips, dbl, eAct, eIdeal, keep: eIdeal > 0 ? 100 * eAct / eIdeal : 0 };
}

const H = { attn: Array.from({ length: N_LAYER }, newHist), ffn: Array.from({ length: N_LAYER }, newHist) };
const t0 = Date.now();
for (let il = 0; il < N_LAYER; il++) {
  {
    const name = `blk.${il}.attn_output.weight`;
    const t = M.tensors.get(name);
    const A = loraTensor(name + '.lora_a');
    const B = loraTensor(name + '.lora_b');
    const rowBytes = 8 * 54;
    const buf = Buffer.alloc(2048 * rowBytes);
    fs.readSync(fdM, buf, 0, buf.length, M.dataStart + t.off);
    const h = H.attn[il];
    for (let o = 0; o < 2048; o++) {
      const bo = o * rowBytes, bv = B[o];
      for (let blk = 0; blk < 8; blk++) {
        const d = decodeBlock(buf, bo + blk * 54);
        const base = blk * 256;
        if (d === 0) { h.weights += 256; continue; }
        const d2 = d * d;
        for (let j = 0; j < 256; j++) push(h, (bv * A[base + j]) / d, trits[j], d2);
        h.weights += 256;
      }
    }
  }
  {
    const name = `blk.${il}.ffn_down_exps.weight`;
    const t = M.tensors.get(name);
    const A = loraTensor(name + '.lora_a');
    const B = loraTensor(name + '.lora_b');
    const rowBytes = 2 * 54;
    const buf = Buffer.alloc(256 * 2048 * rowBytes);
    fs.readSync(fdM, buf, 0, buf.length, M.dataStart + t.off);
    const h = H.ffn[il];
    for (let e = 0; e < 256; e++) {
      const eo = e * 2048 * rowBytes;
      for (let o = 0; o < 2048; o++) {
        const bo = eo + o * rowBytes, bv = B[e * 2048 + o];
        for (let blk = 0; blk < 2; blk++) {
          const d = decodeBlock(buf, bo + blk * 54);
          const base = e * 512 + blk * 256;
          if (d === 0) { h.weights += 256; continue; }
          const d2 = d * d;
          for (let j = 0; j < 256; j++) push(h, (bv * A[base + j]) / d, trits[j], d2);
          h.weights += 256;
        }
      }
    }
  }
  if (il % 4 === 3) console.log(`layer ${il} scanned, ${((Date.now() - t0) / 1000).toFixed(0)}s`);
}
fs.closeSync(fdM);
console.log(`scan done in ${((Date.now() - t0) / 1000).toFixed(0)}s`);

// Dump the per-(module,layer) histograms so arbitrary schedules can be scored
// without re-scanning the model: results/layer_hists.bin
{
  const mods = ['attn', 'ffn'];
  const n = 3 * UBINS;
  const buf = Buffer.alloc(4 + 2 * N_LAYER * (4 + 3 * 4 * n));
  let o = 0;
  buf.writeUInt32LE(N_LAYER, o); o += 4;
  for (const mod of mods) for (let il = 0; il < N_LAYER; il++) {
    const h = H[mod][il];
    buf.writeUInt32LE(h.weights, o); o += 4;
    for (const arr of [h.cnt, h.sd2, h.su2d2]) {
      for (let k = 0; k < n; k++) { buf.writeFloatLE(arr[k], o); o += 4; }
    }
  }
  const hp = path.join(ROOT, 'results', 'layer_hists.bin');
  fs.writeFileSync(hp, buf);
  console.log('wrote ' + hp + ` (${(o / 1048576).toFixed(1)} MiB)`);
}

// ---------------- report ----------------
const header = ['module', 'layer', 'weights', 'rms_u',
  'sig_diff', 'sig_rel', 'sig_dprime', 'muH', 'muL', 'normL'];
for (const s of SCALES) header.push(`flip_pct_${s}`, `dbl_pct_${s}`, `keep_pct_${s}`);
const lines = [header.join(',')];
function rmsU(h) { let num = 0, den = 0; for (let k = 0; k < h.cnt.length; k++) { num += h.su2d2[k]; den += h.sd2[k]; } return den > 0 ? Math.sqrt(num / den) : 0; }
for (const mod of ['attn', 'ffn']) {
  const sig = mod === 'attn' ? sigOut : sigFfn;
  for (let il = 0; il < N_LAYER; il++) {
    const h = H[mod][il], sg = sig.get(il);
    const row = [mod, il, h.weights, rmsU(h).toFixed(4),
      sg.diff.toFixed(3), sg.rel.toFixed(4), sg.dprime.toFixed(3), sg.muH.toFixed(2), sg.muL.toFixed(2), sg.normL.toFixed(2)];
    for (const s of SCALES) {
      const r = evalHist(h, s);
      row.push((100 * r.flips / h.weights).toFixed(3), (100 * r.dbl / h.weights).toFixed(3), r.keep.toFixed(1));
    }
    lines.push(row.join(','));
  }
}
fs.mkdirSync(path.dirname(OUT), { recursive: true });
fs.writeFileSync(OUT, lines.join('\n') + '\n');
console.log('wrote ' + OUT);

// console table: per layer signal + flips at 0.25
console.log('\nlayer |  sig_diff rel  dprime |  attn rms_u flip@.25 keep@.25 |  ffn rms_u flip@.25 keep@.25');
for (let il = 0; il < N_LAYER; il++) {
  const so = sigOut.get(il), sf = sigFfn.get(il);
  const ha = H.attn[il], hf = H.ffn[il];
  const ra = evalHist(ha, 0.25), rf = evalHist(hf, 0.25);
  console.log(`${String(il).padStart(4)} | ${so.diff.toFixed(2).padStart(7)} ${so.rel.toFixed(3)} ${so.dprime.toFixed(3)} | ${rmsU(ha).toFixed(3).padStart(7)} ${(100 * ra.flips / ha.weights).toFixed(2).padStart(6)}% ${ra.keep.toFixed(0).padStart(5)}% | ${rmsU(hf).toFixed(3).padStart(7)} ${(100 * rf.flips / hf.weights).toFixed(2).padStart(6)}% ${rf.keep.toFixed(0).padStart(5)}%`);
}