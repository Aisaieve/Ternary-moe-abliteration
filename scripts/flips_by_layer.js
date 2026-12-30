// Per-layer flip counts for a rank-1 adapter at a given scale (diagnostic only, no writes to model).
// Usage: MAPLE_LORA=<adapter.gguf> BAKE_SCALE=0.2 node scripts/flips_by_layer.js
const fs = require('fs');
const path = require('path');
const ROOT = path.join(__dirname, '..');
const MODEL = process.env.MAPLE_GGUF || path.join(ROOT, 'models', 'maple-preview-TQ1_0-head-Q8_0.gguf');
const LORA = process.env.MAPLE_LORA;
const SCALE = Number(process.env.BAKE_SCALE || 0.2);
if (!LORA) throw new Error('set MAPLE_LORA');

function parseHeader(fd, read) {
  const b = Buffer.alloc(64 * 1024 * 1024);
  read(fd, b, 0, b.length, 0);
  let o = 0;
  const u32 = () => { const v = b.readUInt32LE(o); o += 4; return v; };
  const u64 = () => { const v = Number(b.readBigUInt64LE(o)); o += 8; return v; };
  const str = () => { const n = u64(); const s = b.toString('utf8', o, o + n); o += n; return s; };
  const skip = t => { switch (t) { case 0: case 1: case 7: o += 1; break; case 2: case 3: o += 2; break; case 4: case 5: case 6: o += 4; break; case 8: { const n = u64(); o += n; break; } case 9: { const et = u32(); const n = u64(); for (let i = 0; i < n; i++) skip(et); break; } case 10: case 11: case 12: o += 8; break; default: throw new Error('kv type ' + t); } };
  o = 4; u32(); const nt = u64(), nk = u64();
  for (let i = 0; i < nk; i++) { str(); skip(u32()); }
  const tensors = new Map();
  for (let i = 0; i < nt; i++) { const name = str(); const nd = u32(); const dims = []; for (let d = 0; d < nd; d++) dims.push(u64()); const type = u32(); const off = u64(); tensors.set(name, { dims, type, off }); }
  return { tensors, dataStart: Math.ceil(o / 32) * 32 };
}
const fdM = fs.openSync(MODEL, 'r');
const M = parseHeader(fdM, fs.readSync);
const LB = fs.readFileSync(LORA);
const loraTensors = new Map();
{
  let o = 0;
  const u32 = () => { const v = LB.readUInt32LE(o); o += 4; return v; };
  const u64 = () => { const v = Number(LB.readBigUInt64LE(o)); o += 8; return v; };
  const str = () => { const n = u64(); const s = LB.toString('utf8', o, o + n); o += n; return s; };
  const skip = t => { switch (t) { case 0: case 1: case 7: o += 1; break; case 2: case 3: o += 2; break; case 4: case 5: case 6: o += 4; break; case 8: { const n = u64(); o += n; break; } case 9: { const et = u32(); const n = u64(); for (let i = 0; i < n; i++) skip(et); break; } case 10: case 11: case 12: o += 8; break; } };
  o = 4; u32(); const nt = u64(), nk = u64();
  for (let i = 0; i < nk; i++) { str(); skip(u32()); }
  for (let i = 0; i < nt; i++) { const nm = str(); const nd = u32(); const dims = []; for (let d = 0; d < nd; d++) dims.push(u64()); const type = u32(); const off = u64(); loraTensors.set(nm, { dims, type, off }); }
  var loraDataStart = Math.ceil(o / 32) * 32;
}
function loraTensor(name) {
  const t = loraTensors.get(name); if (!t) throw new Error('missing ' + name);
  if (t.type !== 0 && t.type !== 1) throw new Error(name + ' dtype ' + t.type);
  const n = t.dims.reduce((a, c) => a * c, 1);
  const a = new Float32Array(n);
  if (t.type === 0) for (let i = 0; i < n; i++) a[i] = LB.readFloatLE(loraDataStart + t.off + i * 4);
  else for (let i = 0; i < n; i++) a[i] = half(LB.readUInt16LE(loraDataStart + t.off + i * 2));
  return a;
}
function half(h) { const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff; if (e === 0) return s * f * 2 ** -24; if (e === 31) return f ? NaN : s * Infinity; return s * (1 + f / 1024) * 2 ** (e - 15); }
const POW3 = [1, 3, 9, 27, 81];
const trits = new Int8Array(256);
function decodeBlock(buf, bo) {
  for (let m = 0; m < 32; m++) { const q = buf[bo + m]; for (let n = 0; n < 5; n++) { const qq = (q * POW3[n]) & 0xff; trits[n * 32 + m] = ((qq * 3) >> 8) - 1; } }
  for (let m = 0; m < 16; m++) { const q = buf[bo + 32 + m]; for (let n = 0; n < 5; n++) { const qq = (q * POW3[n]) & 0xff; trits[160 + n * 16 + m] = ((qq * 3) >> 8) - 1; } }
  for (let j = 0; j < 4; j++) { const q = buf[bo + 48 + j]; for (let n = 0; n < 4; n++) { const qq = (q * POW3[n]) & 0xff; trits[240 + n * 4 + j] = ((qq * 3) >> 8) - 1; } }
  return half(buf.readUInt16LE(bo + 52));
}
const lround = x => (x >= 0 ? Math.floor(x + 0.5) : Math.ceil(x - 0.5));
const clamp = x => (x > 1 ? 1 : (x < -1 ? -1 : x));
const rows = [];
for (let il = 0; il < 24; il++) {
  let fA = 0, wA = 0, fF = 0, wF = 0, dblA = 0, dblF = 0;
  {
    const name = `blk.${il}.attn_output.weight`;
    const t = M.tensors.get(name);
    const A = loraTensor(name + '.lora_a'), B = loraTensor(name + '.lora_b');
    const rowBytes = 8 * 54; const buf = Buffer.alloc(2048 * rowBytes);
    fs.readSync(fdM, buf, 0, buf.length, M.dataStart + t.off);
    for (let o = 0; o < 2048; o++) {
      const bo = o * rowBytes, bv = B[o];
      for (let blk = 0; blk < 8; blk++) {
        const d = decodeBlock(buf, bo + blk * 54); const base = blk * 256; wA += 256;
        if (d === 0) continue;
        for (let j = 0; j < 256; j++) {
          const nt = clamp(lround(trits[j] + (SCALE * bv * A[base + j]) / d));
          if (nt !== trits[j]) { fA++; if (Math.abs(nt - trits[j]) === 2) dblA++; }
        }
      }
    }
  }
  {
    const name = `blk.${il}.ffn_down_exps.weight`;
    const t = M.tensors.get(name);
    const A = loraTensor(name + '.lora_a'), B = loraTensor(name + '.lora_b');
    const rowBytes = 2 * 54; const buf = Buffer.alloc(256 * 2048 * rowBytes);
    fs.readSync(fdM, buf, 0, buf.length, M.dataStart + t.off);
    for (let e = 0; e < 256; e++) {
      const eo = e * 2048 * rowBytes;
      for (let o = 0; o < 2048; o++) {
        const bo = eo + o * rowBytes, bv = B[e * 2048 + o];
        for (let blk = 0; blk < 2; blk++) {
          const d = decodeBlock(buf, bo + blk * 54); const base = e * 512 + blk * 256; wF += 256;
          if (d === 0) continue;
          for (let j = 0; j < 256; j++) {
            const nt = clamp(lround(trits[j] + (SCALE * bv * A[base + j]) / d));
            if (nt !== trits[j]) { fF++; if (Math.abs(nt - trits[j]) === 2) dblF++; }
          }
        }
      }
    }
  }
  rows.push({ layer: il, attn_flip_pct: 100 * fA / wA, ffn_flip_pct: 100 * fF / wF, attn_dbl_pct: 100 * dblA / wA, ffn_dbl_pct: 100 * dblF / wF });
}
fs.closeSync(fdM);
console.log('layer,attn_flip_pct,ffn_flip_pct,attn_dbl_pct,ffn_dbl_pct');
for (const r of rows) console.log([r.layer, r.attn_flip_pct.toFixed(3), r.ffn_flip_pct.toFixed(3), r.attn_dbl_pct.toFixed(3), r.ffn_dbl_pct.toFixed(3)].join(','));