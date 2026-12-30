// Repack a GGUF so that ONLY token_embd.weight and output.weight change
// quantization type; every other tensor (the TQ1_0 body) is copied verbatim.
//
// llama.cpp's loader demands a contiguous, sequential tensor layout, so the
// offsets are recomputed and the file is rewritten. Tensors keep their order.
//
//   node scripts/rehead_q4k.js <src-F16-base.gguf> <dst.gguf> [q4_k]
const fs = require('fs');

const TYPE = { F32: 0, F16: 1, Q4_0: 2, Q8_0: 8, Q4_K: 12, Q6_K: 14, TQ1_0: 34 };
const NAME = Object.fromEntries(Object.entries(TYPE).map(([k, v]) => [v, k]));
const TARGET = { q4_k: TYPE.Q4_K };

const src = process.argv[2];
const dst = process.argv[3];
const newType = TARGET[(process.argv[4] || 'q4_k').toLowerCase()];
if (!src || !dst || newType === undefined) { console.error('usage: rehead_q4k.js <src> <dst> [q4_k]'); process.exit(1); }

const QK_K = 256, BLOCK_Q4K = 144;

// block byte size for the types present in the Maple GGUF
function blockBytes(type, n) {
  const per = (blk, w) => (n / w) * blk;
  switch (type) {
    case TYPE.F32: return n * 4;
    case TYPE.F16: return n * 2;
    case TYPE.Q8_0: return per(34, 32);
    case TYPE.Q4_K: return per(BLOCK_Q4K, QK_K);
    case TYPE.Q6_K: return per(210, QK_K);
    case TYPE.TQ1_0: return per(54, QK_K);
    default: throw new Error('unsupported tensor type ' + NAME[type]);
  }
}

// ---------- fp helpers ----------
const f32buf = Buffer.alloc(4);
function f32tof16(v) {
  if (v === 0) return 0;
  f32buf.writeFloatLE(v, 0);
  const x = f32buf.readUInt32LE(0);
  const sign = (x >>> 16) & 0x8000;
  const e = ((x >>> 23) & 0xff) - 127 + 15;
  const mant = x & 0x7fffff;
  if (e <= 0) return sign;
  if (e >= 31) return sign | 0x7c00;
  return (sign | (e << 10) | (mant >>> 13)) & 0xffff;
}
function f16tof32(h) { const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff; if (e === 0) return s * f * 2 ** -24; if (e === 31) return f ? NaN : s * Infinity; return s * (1 + f / 1024) * 2 ** (e - 15); }

// ---------- Q4_K codec ----------
function packScaleMin(sc, mn, out) {
  for (let j = 0; j < 4; j++) {
    out[j] = (sc[j] & 63) | (((sc[j + 4] >> 4) & 3) << 6);
    out[j + 4] = (mn[j] & 63) | (((mn[j + 4] >> 4) & 3) << 6);
  }
  for (let j = 4; j < 8; j++) out[j + 4] = (sc[j] & 0xF) | ((mn[j] & 0xF) << 4);
}
function unpackScaleMin(j, q) {
  if (j < 4) return { d: q[j] & 63, m: q[j + 4] & 63 };
  return { d: (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), m: (q[j + 4] >> 4) | ((q[j] >> 6) << 4) };
}

const enc = Buffer.alloc(BLOCK_Q4K);
function encodeQ4K(x, xo) {
  const mins = new Float32Array(8), maxs = new Float32Array(8);
  let maxRange = 0, maxMin = 0;
  for (let j = 0; j < 8; j++) {
    let mn = Infinity, mx = -Infinity;
    for (let i = 0; i < 32; i++) { const w = x[xo + j * 32 + i]; if (w < mn) mn = w; if (w > mx) mx = w; }
    mins[j] = mn; maxs[j] = mx;
    if (mx - mn > maxRange) maxRange = mx - mn;
    if (-mn > maxMin) maxMin = -mn;
  }
  const d = maxRange > 0 ? maxRange / 15 / 63 : 0;
  const dmin = maxMin > 0 ? maxMin / 63 : 0;
  const sc = new Uint8Array(8), mn8 = new Uint8Array(8);
  for (let j = 0; j < 8; j++) {
    sc[j] = d > 0 ? Math.min(63, Math.max(0, Math.round((maxs[j] - mins[j]) / 15 / d))) : 0;
    mn8[j] = dmin > 0 ? Math.min(63, Math.max(0, Math.round(-mins[j] / dmin))) : 0;
  }
  enc.writeUInt16LE(f32tof16(d), 0);
  enc.writeUInt16LE(f32tof16(dmin), 2);
  packScaleMin(sc, mn8, enc.subarray(4, 16));
  enc.fill(0, 16, BLOCK_Q4K);
  for (let g = 0; g < 4; g++) {
    const j0 = g * 2, j1 = g * 2 + 1;
    const dn0 = d * sc[j0], off0 = dmin * mn8[j0];
    const dn1 = d * sc[j1], off1 = dmin * mn8[j1];
    for (let l = 0; l < 32; l++) {
      const w0 = x[xo + g * 64 + l], w1 = x[xo + g * 64 + 32 + l];
      let q0 = dn0 > 0 ? Math.round((w0 + off0) / dn0) : 0;
      let q1 = dn1 > 0 ? Math.round((w1 + off1) / dn1) : 0;
      if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
      if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
      enc[16 + g * 32 + l] = q0 | (q1 << 4);
    }
  }
  return enc;
}
function decodeQ4K(buf, bo, out) {
  const d = f16tof32(buf.readUInt16LE(bo));
  const dmin = f16tof32(buf.readUInt16LE(bo + 2));
  const q = buf.subarray(bo + 4, bo + 16);
  for (let j = 0; j < 8; j++) {
    const { d: sc, m: mn } = unpackScaleMin(j, q);
    const dn = d * sc, off = dmin * mn;
    for (let i = 0; i < 32; i++) {
      const byte = buf[bo + 16 + (j >> 1) * 32 + i];
      out[j * 32 + i] = dn * ((j & 1) ? (byte >> 4) : (byte & 0xF)) - off;
    }
  }
}

// ---------- header ----------
const fd = fs.openSync(src, 'r');
const fsz = fs.fstatSync(fd).size;
const hb = Buffer.alloc(Math.min(fsz, 64 * 1024 * 1024));
fs.readSync(fd, hb, 0, hb.length, 0);
let o = 0;
const u32 = () => { const v = hb.readUInt32LE(o); o += 4; return v; };
const u64 = () => { const v = Number(hb.readBigUInt64LE(o)); o += 8; return v; };
const str = () => { const n = u64(); const s = hb.toString('utf8', o, o + n); o += n; return s; };
const skip = t => { switch (t) { case 0: case 1: case 7: o += 1; break; case 2: case 3: o += 2; break; case 4: case 5: case 6: o += 4; break; case 8: { const n = u64(); o += n; break; } case 9: { const et = u32(); const n = u64(); for (let i = 0; i < n; i++) skip(et); break; } case 10: case 11: case 12: o += 8; break; default: throw new Error('kv type ' + t); } };
o = 4; u32(); const nt = u64(), nk = u64();
for (let i = 0; i < nk; i++) { str(); skip(u32()); }
const tensors = [];
for (let i = 0; i < nt; i++) {
  const name = str(); const nd = u32(); const dims = []; for (let d = 0; d < nd; d++) dims.push(u64());
  const typePos = o; const type = u32(); const offPos = o; const off = u64();
  tensors.push({ name, dims, type, off, typePos, offPos });
}
const dataStart = Math.ceil(o / 32) * 32;
const baseRel = Math.min(...tensors.map(t => t.off));   // tensor offsets are relative to the data section

const PATCH = new Set(['token_embd.weight', 'output.weight']);
for (const t of tensors) if (PATCH.has(t.name) && t.type !== TYPE.F16) {
  console.error(`${t.name} is ${NAME[t.type]}, not F16 — use the F16 base as the source`);
  process.exit(1);
}

// new sequential layout (relative to the data section)
let cur = baseRel;
for (const t of tensors) {
  const n = t.dims.reduce((a, c) => a * c, 1);
  t.n = n;
  t.newType = PATCH.has(t.name) ? newType : t.type;
  t.newSize = blockBytes(t.newType, n);
  t.oldSize = blockBytes(t.type, n);
  t.newOff = cur;
  cur += t.newSize;
  cur = Math.ceil(cur / 32) * 32;
}
const newTotal = dataStart + cur;

// patch header copy
const hdrc = Buffer.from(hb.subarray(0, dataStart));
for (const t of tensors) {
  hdrc.writeUInt32LE(t.newType, t.typePos);
  const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(t.newOff), 0); b.copy(hdrc, t.offPos);
}

fs.copyFileSync(src, dst);                       // reserve the file, then rewrite
const fdo = fs.openSync(dst, 'r+');
fs.writeSync(fdo, hdrc, 0, hdrc.length, 0);

const CH = 8 * 1024 * 1024;
const buf = Buffer.alloc(CH);
const f32 = new Float32Array(QK_K);
let errSum = 0, valSum = 0, errMax = 0;

for (const t of tensors) {
  const t0 = Date.now();
  if (!PATCH.has(t.name)) {
    let done = 0;
    while (done < t.oldSize) {
      const n = Math.min(CH, t.oldSize - done);
      fs.readSync(fd, buf, 0, n, dataStart + t.off + done);
      fs.writeSync(fdo, buf, 0, n, dataStart + t.newOff + done);
      done += n;
    }
  } else {
    const blocks = t.n / QK_K;
    const perIn = QK_K * 2, perOut = BLOCK_Q4K;
    const inBuf = Buffer.alloc(Math.min(blocks, 4096) * perIn);
    let done = 0;
    while (done < blocks) {
      const nb = Math.min(4096, blocks - done);
      fs.readSync(fd, inBuf, 0, nb * perIn, dataStart + t.off + done * perIn);
      const outBuf = Buffer.alloc(nb * perOut);
      for (let b = 0; b < nb; b++) {
        for (let i = 0; i < QK_K; i++) f32[i] = f16tof32(inBuf.readUInt16LE(b * perIn + i * 2));
        const e = encodeQ4K(f32, 0);
        e.copy(outBuf, b * perOut);
        if (b % 61 === 0) {
          const rec = new Float32Array(QK_K);
          decodeQ4K(Buffer.from(e), 0, rec);
          for (let i = 0; i < QK_K; i++) { const d = Math.abs(rec[i] - f32[i]); errSum += d; if (d > errMax) errMax = d; valSum += Math.abs(f32[i]); }
        }
      }
      fs.writeSync(fdo, outBuf, 0, outBuf.length, dataStart + t.newOff + done * perOut);
      done += nb;
    }
    console.log(`  ${t.name}: mean|err| ${(100 * errSum / (valSum || 1)).toFixed(2)}% of mean|w|, max|err| ${errMax.toFixed(4)}, ${((Date.now() - t0) / 1000).toFixed(0)}s`);
  }
}

fs.ftruncateSync(fdo, newTotal);
fs.closeSync(fdo);
fs.closeSync(fd);
console.log(`wrote ${dst}  ${(newTotal / 2 ** 30).toFixed(2)} GiB  (token_embd + output -> ${NAME[newType]})`);
