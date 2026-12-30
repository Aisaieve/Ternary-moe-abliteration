// Bake the rank-1 adapter delta into a copy of the TQ1_0 model.
// The original model file is never modified.
const fs = require('fs');
const path = require('path');
const ROOT = path.join(__dirname, '..');

const MODEL = process.env.MAPLE_GGUF || path.join(ROOT, 'models', 'maple-preview-TQ1_0-head-Q8_0.gguf');
const LORA = process.env.MAPLE_LORA || path.join(ROOT, 'adapters', 'maple-abliterated-lora.gguf');
const OUT = process.env.MAPLE_OUT || path.join(ROOT, 'models', 'maple-preview-TQ1_0-head-Q8_0-abliterated.gguf');
const SCALE = Number(process.env.BAKE_SCALE || 0.2);
// Optional per-(module, layer) schedule: JSON {"name":..., "attn":[24], "ffn":[24]}.
// When BAKE_SCHEDULE is set it overrides BAKE_SCALE. A layer with scale 0 is not touched.
const SCHEDULE_PATH = process.env.BAKE_SCHEDULE || '';
let SCHED = null;
if (SCHEDULE_PATH) {
  SCHED = JSON.parse(fs.readFileSync(SCHEDULE_PATH, 'utf8'));
  for (const m of ['attn', 'ffn']) {
    if (!Array.isArray(SCHED[m]) || SCHED[m].length !== 24 || SCHED[m].some(x => !(Number(x) >= 0))) throw new Error(`bad schedule.${m} in ${SCHEDULE_PATH}`);
  }
}
const scaleFor = (mod, il) => SCHED ? Number(SCHED[mod][il]) : SCALE;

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

const TQ1_0 = 34;
for (const n of ['blk.0.attn_output.weight', 'blk.0.ffn_down_exps.weight',
                 'blk.23.attn_output.weight', 'blk.23.ffn_down_exps.weight']) {
  const t = M.tensors.get(n);
  if (!t) throw new Error('missing tensor ' + n);
  if (t.type !== TQ1_0) throw new Error(`${n} is ggml type ${t.type}, expected TQ1_0 (34)`);
}

// adapter tensors parsed once (F32 or F16)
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
  if (t.type !== 0 && t.type !== 1) throw new Error(name + ' is neither F32 nor F16');
  const n = t.dims.reduce((a, c) => a * c, 1);
  const a = new Float32Array(n);
  if (t.type === 0) {
    for (let i = 0; i < n; i++) a[i] = LB.readFloatLE(loraDataStart + t.off + i * 4);
  } else {
    for (let i = 0; i < n; i++) a[i] = half(LB.readUInt16LE(loraDataStart + t.off + i * 2));
  }
  return a;
}

const POW3 = [1, 3, 9, 27, 81];
const trits = new Int8Array(256);
function decodeBlock(buf, bo) {
  for (let m = 0; m < 32; m++) {
    const q = buf[bo + m];
    for (let n = 0; n < 5; n++) { const qq = (q * POW3[n]) & 0xff; trits[n * 32 + m] = ((qq * 3) >> 8) - 1; }
  }
  for (let m = 0; m < 16; m++) {
    const q = buf[bo + 32 + m];
    for (let n = 0; n < 5; n++) { const qq = (q * POW3[n]) & 0xff; trits[160 + n * 16 + m] = ((qq * 3) >> 8) - 1; }
  }
  for (let j = 0; j < 4; j++) {
    const q = buf[bo + 48 + j];
    for (let n = 0; n < 4; n++) { const qq = (q * POW3[n]) & 0xff; trits[240 + n * 4 + j] = ((qq * 3) >> 8) - 1; }
  }
  return half(buf.readUInt16LE(bo + 52));
}
function encodeBlock(buf, bo) {
  let p = bo;
  for (let m = 0; m < 32; m++) { let q = 0; for (let n = 0; n < 5; n++) q = q * 3 + (trits[m + n * 32] + 1); buf[p++] = ((q * 256 + 242) / 243) | 0; }
  for (let m = 0; m < 16; m++) { let q = 0; for (let n = 0; n < 5; n++) q = q * 3 + (trits[160 + m + n * 16] + 1); buf[p++] = ((q * 256 + 242) / 243) | 0; }
  for (let j = 0; j < 4; j++) { let q = 0; for (let m = 0; m < 4; m++) q = q * 3 + (trits[240 + j + m * 4] + 1); q *= 3; buf[p++] = ((q * 256 + 242) / 243) | 0; }
}
function half(h) { const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff; if (e === 0) return s * f * 2 ** -24; if (e === 31) return f ? NaN : s * Infinity; return s * (1 + f / 1024) * 2 ** (e - 15); }
function lround(x) { return x >= 0 ? Math.floor(x + 0.5) : Math.ceil(x - 0.5); }

// self-test: decode+encode must be stable
{
  const t = M.tensors.get('blk.0.attn_output.weight');
  const b = Buffer.alloc(432);
  fs.readSync(fdM, b, 0, 432, M.dataStart + t.off);
  const orig = Buffer.from(b.subarray(0, 54));
  const d = decodeBlock(b, 0);
  encodeBlock(b, 0);
  if (d !== 0 && !orig.equals(b.subarray(0, 54))) throw new Error('TQ1_0 round-trip mismatch');
  console.log('round-trip OK');
}

// rank (number of parallel directions) is stored in dims[1] of the lora_a tensor
function rankOf(name) { const t = loraTensors.get(name + '.lora_a'); if (!t) throw new Error('missing ' + name + '.lora_a'); return t.dims.length >= 2 ? t.dims[1] : 1; }

fs.copyFileSync(MODEL, OUT);
const fdO = fs.openSync(OUT, 'r+');
console.log(SCHED ? `baking schedule=${SCHED.name || SCHEDULE_PATH} -> ${OUT}` : `baking scale=${SCALE} -> ${OUT}`);

let totalFlip = 0, totalW = 0;
const t0 = Date.now();
for (let il = 0; il < 24; il++) {
  const sA = scaleFor('attn', il), sF = scaleFor('ffn', il);
  // attention output: [2048, 2048]
  if (sA <= 0) totalW += 2048 * 2048; else {
    const name = `blk.${il}.attn_output.weight`;
    const t = M.tensors.get(name);
    const A = loraTensor(name + '.lora_a');
    const B = loraTensor(name + '.lora_b');
    const RA = rankOf(name); // rank: A[i + 2048*kk], B[kk + RA*o]
    const rowBytes = 8 * 54;
    const buf = Buffer.alloc(2048 * rowBytes);
    fs.readSync(fdM, buf, 0, buf.length, M.dataStart + t.off);
    for (let o = 0; o < 2048; o++) {
      const bo = o * rowBytes;
      if (RA === 1) {
        const bv = B[o];
        for (let blk = 0; blk < 8; blk++) {
          const d = decodeBlock(buf, bo + blk * 54);
          if (d !== 0) {
            const base = blk * 256;
            for (let j = 0; j < 256; j++) {
              const nt = lround(trits[j] + (sA * bv * A[base + j]) / d);
              const cl = nt > 1 ? 1 : (nt < -1 ? -1 : nt);
              if (cl !== trits[j]) totalFlip++;
              trits[j] = cl;
            }
            encodeBlock(buf, bo + blk * 54);
          }
          totalW += 256;
        }
      } else {
        const bs = new Float64Array(RA);
        for (let kk = 0; kk < RA; kk++) bs[kk] = B[kk + RA * o];
        for (let blk = 0; blk < 8; blk++) {
          const d = decodeBlock(buf, bo + blk * 54);
          if (d !== 0) {
            const base = blk * 256;
            for (let j = 0; j < 256; j++) {
              const i = base + j;
              let u = 0;
              for (let kk = 0; kk < RA; kk++) u += bs[kk] * A[i + 2048 * kk];
              const nt = lround(trits[j] + (sA * u) / d);
              const cl = nt > 1 ? 1 : (nt < -1 ? -1 : nt);
              if (cl !== trits[j]) totalFlip++;
              trits[j] = cl;
            }
            encodeBlock(buf, bo + blk * 54);
          }
          totalW += 256;
        }
      }
    }
    fs.writeSync(fdO, buf, 0, buf.length, M.dataStart + t.off);
  }
  // expert down: [512, 2048, 256]
  if (sF <= 0) totalW += 256 * 512 * 2048; else {
    const name = `blk.${il}.ffn_down_exps.weight`;
    const t = M.tensors.get(name);
    const A = loraTensor(name + '.lora_a');
    const B = loraTensor(name + '.lora_b');
    const RF = rankOf(name); // rank: A[i + 512*(kk + RF*e)], B[kk + RF*(o + 2048*e)]
    const rowBytes = 2 * 54;
    const buf = Buffer.alloc(256 * 2048 * rowBytes);
    fs.readSync(fdM, buf, 0, buf.length, M.dataStart + t.off);
    for (let e = 0; e < 256; e++) {
      const eo = e * 2048 * rowBytes;
      if (RF === 1) {
        for (let o = 0; o < 2048; o++) {
          const bo = eo + o * rowBytes;
          const bv = B[e * 2048 + o];
          for (let blk = 0; blk < 2; blk++) {
            const d = decodeBlock(buf, bo + blk * 54);
            if (d !== 0) {
              const base = e * 512 + blk * 256;
              for (let j = 0; j < 256; j++) {
                const nt = lround(trits[j] + (sF * bv * A[base + j]) / d);
                const cl = nt > 1 ? 1 : (nt < -1 ? -1 : nt);
                if (cl !== trits[j]) totalFlip++;
                trits[j] = cl;
              }
              encodeBlock(buf, bo + blk * 54);
            }
            totalW += 256;
          }
        }
      } else {
        for (let o = 0; o < 2048; o++) {
          const bo = eo + o * rowBytes;
          const bs = new Float64Array(RF);
          for (let kk = 0; kk < RF; kk++) bs[kk] = B[kk + RF * (o + 2048 * e)];
          for (let blk = 0; blk < 2; blk++) {
            const d = decodeBlock(buf, bo + blk * 54);
            if (d !== 0) {
              const base = blk * 256;
              for (let j = 0; j < 256; j++) {
                const i = base + j;
                let u = 0;
                for (let kk = 0; kk < RF; kk++) u += bs[kk] * A[i + 512 * (kk + RF * e)];
                const nt = lround(trits[j] + (sF * u) / d);
                const cl = nt > 1 ? 1 : (nt < -1 ? -1 : nt);
                if (cl !== trits[j]) totalFlip++;
                trits[j] = cl;
              }
              encodeBlock(buf, bo + blk * 54);
            }
            totalW += 256;
          }
        }
      }
    }
    fs.writeSync(fdO, buf, 0, buf.length, M.dataStart + t.off);
  }
  console.log(`layer ${il} done, s=${sA}/${sF}, flips=${totalFlip}, ${((Date.now() - t0) / 1000).toFixed(1)}s`);
}
fs.closeSync(fdO);
fs.closeSync(fdM);
console.log(`finished: ${totalFlip}/${totalW} trits flipped (${(100 * totalFlip / totalW).toFixed(3)}%)`);
