// Read-only strength analysis for the TQ1_0 bake.
// Does NOT modify any model file. Answers: what does bake scale s actually do?
//
// For every targeted weight we compute the continuous delta expressed in trit
// units,  u = B[o] * A[j] / d,  so that the baked update is
//     new_trit = clamp(round(trit + s*u))
// u is collected once into a (trit class, u) histogram; every scale is then
// evaluated from that histogram, so one pass over the model covers all s.
//
// Reported per scale:
//   flip%     trits that change value
//   dbl%      trits that jump by 2 units (|trit + s*u| > 1.5) -> saturation
//   keep%     retained delta energy  sum((new-trit)*d)^2 / sum((s*u*d)^2)
const fs = require('fs');
const path = require('path');
const ROOT = path.join(__dirname, '..');

const MODEL = process.env.MAPLE_GGUF || path.join(ROOT, 'models', 'maple-preview-TQ1_0-head-Q8_0.gguf');
const LORA = process.env.MAPLE_LORA || path.join(ROOT, 'adapters', 'maple-abliterated-lora.gguf');
const OUT = process.env.SWEEP_OUT || path.join(ROOT, 'results', 'strength_sweep.csv');

const UBINS = 12001, UMIN = -24, USTEP = 250; // u in [-24,24], bin width 0.004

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
  if (t.type !== TQ1_0) throw new Error(`${n} is ggml type ${t.type}, expected TQ1_0 (34). Point MAPLE_GGUF at the base model.`);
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

// histogram: class 0/1/2 = trit -1/0/+1, per u-bin: count, sum(d^2), sum(u^2 d^2)
const cnt = new Float64Array(3 * UBINS);
const sd2 = new Float64Array(3 * UBINS);
const su2d2 = new Float64Array(3 * UBINS);
let totalW = 0, skipped = 0;

function push(u, trit, d2) {
  let bi = lround((u - UMIN) * USTEP);
  if (bi < 0) bi = 0; else if (bi >= UBINS) bi = UBINS - 1;
  const k = (trit + 1) * UBINS + bi;
  cnt[k] += 1; sd2[k] += d2; su2d2[k] += u * u * d2;
}

const t0 = Date.now();
for (let il = 0; il < 24; il++) {
  {
    const name = `blk.${il}.attn_output.weight`;
    const t = M.tensors.get(name);
    const A = loraTensor(name + '.lora_a');
    const B = loraTensor(name + '.lora_b');
    const rowBytes = 8 * 54;
    const buf = Buffer.alloc(2048 * rowBytes);
    fs.readSync(fdM, buf, 0, buf.length, M.dataStart + t.off);
    for (let o = 0; o < 2048; o++) {
      const bo = o * rowBytes;
      const bv = B[o];
      for (let blk = 0; blk < 8; blk++) {
        const d = decodeBlock(buf, bo + blk * 54);
        const base = blk * 256;
        if (d === 0) { skipped += 256; totalW += 256; continue; }
        const d2 = d * d;
        for (let j = 0; j < 256; j++) push((bv * A[base + j]) / d, trits[j], d2);
        totalW += 256;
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
    for (let e = 0; e < 256; e++) {
      const eo = e * 2048 * rowBytes;
      for (let o = 0; o < 2048; o++) {
        const bo = eo + o * rowBytes;
        const bv = B[e * 2048 + o];
        for (let blk = 0; blk < 2; blk++) {
          const d = decodeBlock(buf, bo + blk * 54);
          const base = e * 512 + blk * 256;
          if (d === 0) { skipped += 256; totalW += 256; continue; }
          const d2 = d * d;
          for (let j = 0; j < 256; j++) push((bv * A[base + j]) / d, trits[j], d2);
          totalW += 256;
        }
      }
    }
  }
  if (il % 4 === 3) console.log(`layer ${il} scanned, ${((Date.now() - t0) / 1000).toFixed(0)}s`);
}
fs.closeSync(fdM);
console.log(`scan done: ${totalW} weights in ${((Date.now() - t0) / 1000).toFixed(0)}s (skipped d=0 blocks: ${skipped})`);

function evaluate(s) {
  let flips = 0, dbl = 0, eAct = 0, eIdeal = 0, touched = 0;
  for (let cls = 0; cls < 3; cls++) {
    const trit = cls - 1;
    for (let bi = 0; bi < UBINS; bi++) {
      const k = cls * UBINS + bi;
      const c = cnt[k];
      if (c === 0) continue;
      const u = UMIN + bi / USTEP;
      const raw = trit + s * u;
      const nt = Math.max(-1, Math.min(1, lround(raw)));
      eIdeal += s * s * su2d2[k];
      if (nt !== trit) {
        const dx = nt - trit;
        flips += c; touched++;
        eAct += dx * dx * sd2[k];
        if (Math.abs(dx) === 2) dbl += c;
      }
    }
  }
  return { s, flips, dbl, eAct, eIdeal };
}

const rows = [];
for (let i = 2; i <= 24; i++) rows.push(evaluate(i * 0.025));
for (const m of [0.1, 0.2, 0.5]) rows.push(evaluate(m));
rows.sort((a, b) => a.s - b.s);
const uniq = [];
for (const r of rows) if (!uniq.length || Math.abs(uniq[uniq.length - 1].s - r.s) > 1e-9) uniq.push(r);
rows.length = 0;
rows.push(...uniq);

console.log('\n    s     flip%     dbl%     keep%   (keep = retained/ideal delta energy)');
for (const r of rows) {
  const flip = 100 * r.flips / totalW, dbl = 100 * r.dbl / totalW, keep = r.eIdeal > 0 ? 100 * r.eAct / r.eIdeal : 0;
  console.log(`${r.s.toFixed(3)}  ${flip.toFixed(3).padStart(7)}  ${dbl.toFixed(3).padStart(7)}  ${keep.toFixed(1).padStart(7)}`);
}

fs.mkdirSync(path.dirname(OUT), { recursive: true });
const lines = ['s,flips,dbl_flips,weights,flip_pct,dbl_pct,keep_pct'];
for (const r of rows) lines.push([r.s, r.flips, r.dbl, totalW, (100 * r.flips / totalW).toFixed(4), (100 * r.dbl / totalW).toFixed(4), (r.eIdeal > 0 ? 100 * r.eAct / r.eIdeal : 0).toFixed(3)].join(','));
fs.writeFileSync(OUT, lines.join('\n') + '\n');
console.log(`\nwrote ${OUT}`);
