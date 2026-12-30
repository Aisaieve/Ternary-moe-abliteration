// Random-flip control bake: flip the SAME number of trits per tensor as a
// reference bake schedule, but at uniformly random positions (and a random
// +/-1 trit step). Same tensor set (attn_output / ffn_down_exps), same output
// size, scale untouched. Used to separate "which trits flip" from "how many".
//
//   FLIP_CSV=results/schedule_rel15.csv SEED=1 MAPLE_OUT=<out.gguf> node scripts/bake_random.js
//
// Env: MAPLE_GGUF (base), MAPLE_OUT, FLIP_CSV (module,layer,...,flips),
//      SEED (default 1).
const fs = require('fs');
const path = require('path');
const ROOT = path.join(__dirname, '..');
const MODEL = process.env.MAPLE_GGUF || path.join(ROOT, 'models', 'maple-preview-TQ1_0-head-Q8_0.gguf');
const OUT = process.env.MAPLE_OUT;
if (!OUT) throw new Error('set MAPLE_OUT');
const FLIP_CSV = process.env.FLIP_CSV || path.join(ROOT, 'results', 'schedule_rel15.csv');
const SEED = Number(process.env.SEED || 1);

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

function half(h) { const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff; if (e === 0) return s * f * 2 ** -24; if (e === 31) return f ? NaN : s * Infinity; return s * (1 + f / 1024) * 2 ** (e - 15); }
const POW3 = [1, 3, 9, 27, 81];
const trits = new Int8Array(256);
function decodeBlock(buf, bo) {
  for (let m = 0; m < 32; m++) { const q = buf[bo + m]; for (let n = 0; n < 5; n++) { const qq = (q * POW3[n]) & 0xff; trits[n * 32 + m] = ((qq * 3) >> 8) - 1; } }
  for (let m = 0; m < 16; m++) { const q = buf[bo + 32 + m]; for (let n = 0; n < 5; n++) { const qq = (q * POW3[n]) & 0xff; trits[160 + n * 16 + m] = ((qq * 3) >> 8) - 1; } }
  for (let j = 0; j < 4; j++) { const q = buf[bo + 48 + j]; for (let n = 0; n < 4; n++) { const qq = (q * POW3[n]) & 0xff; trits[240 + n * 4 + j] = ((qq * 3) >> 8) - 1; } }
  return half(buf.readUInt16LE(bo + 52));
}
function encodeBlock(buf, bo) {
  let p = bo;
  for (let m = 0; m < 32; m++) { let q = 0; for (let n = 0; n < 5; n++) q = q * 3 + (trits[m + n * 32] + 1); buf[p++] = ((q * 256 + 242) / 243) | 0; }
  for (let m = 0; m < 16; m++) { let q = 0; for (let n = 0; n < 5; n++) q = q * 3 + (trits[160 + m + n * 16] + 1); buf[p++] = ((q * 256 + 242) / 243) | 0; }
  for (let j = 0; j < 4; j++) { let q = 0; for (let m = 0; m < 4; m++) q = q * 3 + (trits[240 + j + m * 4] + 1); q *= 3; buf[p++] = ((q * 256 + 242) / 243) | 0; }
}

// xorshift32 PRNG
let rs = (SEED * 2654435761 + 12345) >>> 0;
if (rs === 0) rs = 0x9E3779B9;
function rnd() { rs ^= rs << 13; rs >>>= 0; rs ^= rs >>> 17; rs ^= rs << 5; rs >>>= 0; return rs / 4294967296; }
function ri32() { rs ^= rs << 13; rs >>>= 0; rs ^= rs >>> 17; rs ^= rs << 5; rs >>>= 0; return rs >>> 0; }

// per-tensor flip counts from the schedule csv
const counts = new Map();
for (const line of fs.readFileSync(FLIP_CSV, 'utf8').trim().split(/\r?\n/).slice(1)) {
  const c = line.split(',');
  counts.set(c[0] + ',' + c[1], Number(c[4]));
}

const fdM = fs.openSync(MODEL, 'r');
const M = parseHeader(fdM, fs.readSync);
fs.copyFileSync(MODEL, OUT);
const fdO = fs.openSync(OUT, 'r+');
let totalFlip = 0, totalW = 0;
const t0 = Date.now();
for (let il = 0; il < 24; il++) {
  for (const [mod, name] of [['attn', `blk.${il}.attn_output.weight`], ['ffn', `blk.${il}.ffn_down_exps.weight`]]) {
    const t = M.tensors.get(name);
    if (!t || t.type !== 34) throw new Error('not TQ1_0: ' + name);
    const nBlocks = t.dims.reduce((a, c) => a * c, 1) / 256;
    const buf = Buffer.alloc(nBlocks * 54);
    fs.readSync(fdM, buf, 0, buf.length, M.dataStart + t.off);
    let k = counts.get(mod + ',' + il) || 0;
    if (k > nBlocks * 256) throw new Error('count too large ' + name);
    let remaining = nBlocks * 256;
    let p = k / remaining;
    let f = 0;
    for (let b = 0; b <= nBlocks; b++) {
      if (b === nBlocks) { if (k !== 0) throw new Error('sampling mismatch ' + name + ' left ' + k); break; }
      decodeBlock(buf, b * 54);
      const d = half(buf.readUInt16LE(b * 54 + 52));
      if (d !== 0) {
        for (let j = 0; j < 256; j++) {
          if (k > 0 && (ri32() < p * 4294967296)) {
            const t0v = trits[j];
            if (t0v === 1) trits[j] = 0;
            else if (t0v === -1) trits[j] = 0;
            else trits[j] = (ri32() & 1) ? 1 : -1;
            k--; f++; remaining--;
            p = remaining > 0 ? k / remaining : 0;
          } else {
            remaining--;
            if (remaining > 0) p = k / remaining;
          }
        }
      } else {
        remaining -= 256;
        p = remaining > 0 ? k / remaining : 0;
      }
      encodeBlock(buf, b * 54);
    }
    fs.writeSync(fdO, buf, 0, buf.length, M.dataStart + t.off);
    totalFlip += f; totalW += nBlocks * 256;
  }
  if ((il + 1) % 4 === 0) console.log(`layer ${il} done, flips=${totalFlip}, ${((Date.now() - t0) / 1000).toFixed(1)}s`);
}
fs.closeSync(fdO); fs.closeSync(fdM);
console.log(`finished: ${totalFlip}/${totalW} trits flipped (${(100 * totalFlip / totalW).toFixed(3)}%)`);
console.log('wrote ' + OUT);
