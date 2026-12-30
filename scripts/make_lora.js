const fs = require('fs');
const path = require('path');
const ROOT = path.join(__dirname, '..');
const MODEL = process.env.MAPLE_GGUF
  || process.argv.find(a => a.toLowerCase().endsWith('.gguf'))
  || path.join(ROOT, 'models', 'maple-preview-TQ1_0-head-Q8_0.gguf');
const ATTN_ONLY = process.argv.includes('--attn-only');
const OUT = process.env.MAPLE_ADAPTER_OUT
  ? path.resolve(process.env.MAPLE_ADAPTER_OUT)
  : path.join(ROOT, 'adapters', ATTN_ONLY ? 'maple-abliterated-attn.gguf' : 'maple-built-lora.gguf');
fs.mkdirSync(path.dirname(OUT), { recursive: true });
// Rank of the adapter (number of parallel directions per layer/module).
const RANK = Number(process.env.ADAPTER_RANK || 1);
const ALIGN = 32;

// ---------- GGUF reader ----------
const fd = fs.openSync(MODEL, 'r');
const size = fs.fstatSync(fd).size;
const head = Buffer.alloc(64 * 1024 * 1024);
const headLen = fs.readSync(fd, head, 0, head.length, 0);
let o = 0;
const u8 = () => head.readUInt8(o++);
const u16 = () => { const v = head.readUInt16LE(o); o += 2; return v; };
const u32 = () => { const v = head.readUInt32LE(o); o += 4; return v; };
const u64 = () => { const v = Number(head.readBigUInt64LE(o)); o += 8; return v; };
const i8 = () => { const v = head.readInt8(o++); return v; };
const i16 = () => { const v = head.readInt16LE(o); o += 2; return v; };
const i32 = () => { const v = head.readInt32LE(o); o += 4; return v; };
const f32r = () => { const v = head.readFloatLE(o); o += 4; return v; };
const f64r = () => { const v = head.readDoubleLE(o); o += 8; return v; };
const str = () => { const n = u64(); const s = head.toString('utf8', o, o + n); o += n; return s; };
function skipVal(t) {
  switch (t) {
    case 0: o += 1; break; case 1: o += 1; break; case 2: o += 2; break; case 3: o += 2; break;
    case 4: o += 4; break; case 5: o += 4; break; case 6: o += 4; break; case 7: o += 1; break;
    case 8: { const n = u64(); o += n; break; }
    case 9: { const et = u32(); const n = u64(); for (let i = 0; i < n; i++) skipVal(et); break; }
    case 10: o += 8; break; case 11: o += 8; break; case 12: o += 8; break;
    default: throw new Error('bad type ' + t);
  }
}
function readVal(t) {
  switch (t) {
    case 0: return u8(); case 1: return i8(); case 2: return u16(); case 3: return i16();
    case 4: return u32(); case 5: return i32(); case 6: return f32r(); case 7: return u8() !== 0;
    case 8: return str(); case 10: return u64(); case 11: return Number(BigInt(head.readBigInt64LE(o += 8) - 8n)); // unused
    case 12: return f64r();
    default: throw new Error('val type ' + t);
  }
}
if (head.toString('ascii', 0, 4) !== 'GGUF') throw new Error('not gguf');
o = 4;
const version = u32();
const nTensors = u64();
const nKv = u64();
let alignment = 32;
for (let i = 0; i < nKv; i++) {
  const k = str(); const t = u32();
  if (k === 'general.alignment') { alignment = u32(); continue; }
  skipVal(t);
}
const tensors = new Map();
for (let i = 0; i < nTensors; i++) {
  const name = str();
  const nd = u32();
  const dims = [];
  for (let d = 0; d < nd; d++) dims.push(u64());
  const type = u32();
  const off = u64();
  tensors.set(name, { dims, type, off });
}
const dataStart = Math.ceil(o / alignment) * alignment;
console.log('model:', { version, nTensors, dataStart, alignment });

// ---------- TQ1_0 ----------
const POW3 = [1, 3, 9, 27, 81];
const TQ_BLOCK = 54, TQ_QK = 256;
function half(h) {
  const s = (h & 0x8000) ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x3ff;
  if (e === 0) return s * f * 2 ** -24;
  if (e === 31) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * 2 ** (e - 15);
}
// accumulate w * trit into acc[base + idx] for one 54-byte block
function addBlock(buf, bo, acc, base, scale) {
  const d = half(buf.readUInt16LE(bo + 52)) * scale;
  const qs = bo, qh = bo + 48;
  let idx = base;
  for (let n = 0; n < 5; n++) {
    const p = POW3[n];
    for (let m = 0; m < 32; m++) {
      const q = buf[qs + m] * p;
      acc[idx++] += (((q * 3) >> 8) - 1) * d;
    }
  }
  for (let n = 0; n < 5; n++) {
    const p = POW3[n];
    for (let m = 0; m < 16; m++) {
      const q = buf[qs + 32 + m] * p;
      acc[idx++] += (((q * 3) >> 8) - 1) * d;
    }
  }
  for (let n = 0; n < 4; n++) {
    const p = POW3[n];
    for (let j = 0; j < 4; j++) {
      const q = buf[qh + j] * p;
      acc[idx++] += (((q * 3) >> 8) - 1) * d;
    }
  }
}

function readTensorData(name, bufSize) {
  const t = tensors.get(name);
  if (!t) throw new Error('missing tensor ' + name);
  const b = Buffer.alloc(bufSize);
  fs.readSync(fd, b, 0, bufSize, dataStart + t.off);
  return { b, t };
}

// ---------- directions ----------
function readF32(path, n) { const b = fs.readFileSync(path); if (b.length !== n * 4) throw new Error('bad ' + path); const a = new Float32Array(n); for (let i = 0; i < n; i++) a[i] = b.readFloatLE(i * 4); return a; }
const N_LAYER = 24, N_EMBD = 2048, N_FF = 512, N_EXP = 256;
// Direction files: [layer][rank][dim] float32.  LEFT_* files are optional and hold the
// "removal" vector (lora_b) when it differs from the probe direction (lora_a), e.g. LEACE.
const dirAttn = readF32(process.env.DIR_ATTN || path.join(ROOT, 'data', 'directions', 'dir_attn.f32'), N_LAYER * RANK * N_EMBD);
const dirMlp = readF32(process.env.DIR_MLP || path.join(ROOT, 'data', 'directions', 'dir_mlp.f32'), N_LAYER * RANK * N_EMBD);
const leftAttn = process.env.LEFT_ATTN ? readF32(process.env.LEFT_ATTN, N_LAYER * RANK * N_EMBD) : dirAttn;
const leftMlp = process.env.LEFT_MLP ? readF32(process.env.LEFT_MLP, N_LAYER * RANK * N_EMBD) : dirMlp;
const rvOf = (arr, il, kk) => arr.subarray((il * RANK + kk) * N_EMBD, (il * RANK + kk + 1) * N_EMBD);

// ---------- build lora tensors ----------
const outTensors = []; // {name, dims, data}
function f32buf(arrOrLen, fill) {
  const b = Buffer.alloc(arrOrLen * 4);
  if (fill) { for (let i = 0; i < arrOrLen; i++) b.writeFloatLE(fill(i), i * 4); }
  return b;
}
const t0 = Date.now();
for (let il = 0; il < N_LAYER; il++) {
  // attention output: [in=2048, out=2048]
  {
    const name = `blk.${il}.attn_output.weight`;
    const tt = tensors.get(name);
    if (!tt || tt.dims[0] !== N_EMBD || tt.dims[1] !== N_EMBD) throw new Error('attn dims ' + JSON.stringify(tt));
    const rowBytes = (N_EMBD / TQ_QK) * TQ_BLOCK;
    const bufLen = N_EMBD * rowBytes;
    const { b } = readTensorData(name, bufLen);
    const aBuf = Buffer.alloc(N_EMBD * RANK * 4); // [in, rank]
    const bBuf = Buffer.alloc(N_EMBD * RANK * 4); // [rank, out] -> idx kk + RANK*o
    for (let kk = 0; kk < RANK; kk++) {
      const rA = rvOf(dirAttn, il, kk);
      const lA = rvOf(leftAttn, il, kk);
      const A = new Float64Array(N_EMBD);
      for (let o = 0; o < N_EMBD; o++) {
        const rv = rA[o];
        if (rv === 0) continue;
        const bo = o * rowBytes;
        for (let blk = 0; blk < N_EMBD / TQ_QK; blk++) addBlock(b, bo + blk * TQ_BLOCK, A, blk * TQ_QK, rv);
      }
      for (let i = 0; i < N_EMBD; i++) aBuf.writeFloatLE(A[i], (kk * N_EMBD + i) * 4);
      for (let o = 0; o < N_EMBD; o++) bBuf.writeFloatLE(-lA[o], (kk + RANK * o) * 4);
    }
    outTensors.push({ name: name + '.lora_a', dims: [N_EMBD, RANK], data: aBuf });
    outTensors.push({ name: name + '.lora_b', dims: [RANK, N_EMBD], data: bBuf });
  }

  // experts down: [in=512, out=2048, n_exp=256]
  if (!ATTN_ONLY) {
    const name = `blk.${il}.ffn_down_exps.weight`;
    const tt = tensors.get(name);
    if (!tt || tt.dims[0] !== N_FF || tt.dims[1] !== N_EMBD || tt.dims[2] !== N_EXP) throw new Error('exp dims ' + JSON.stringify(tt));
    const rowBytes = (N_FF / TQ_QK) * TQ_BLOCK;
    const perExp = N_EMBD * rowBytes;
    const total = N_EXP * perExp;
    const { b } = readTensorData(name, total);
    const aBuf = Buffer.alloc(N_EXP * RANK * N_FF * 4); // [in, rank, n_exp] -> idx i + N_FF*(kk + RANK*e)
    const bBuf = Buffer.alloc(N_EXP * RANK * N_EMBD * 4); // [rank, out, n_exp] -> idx kk + RANK*(o + N_EMBD*e)
    for (let e = 0; e < N_EXP; e++) {
      const eo = e * perExp;
      for (let kk = 0; kk < RANK; kk++) {
        const rM = rvOf(dirMlp, il, kk);
        const lM = rvOf(leftMlp, il, kk);
        const A = new Float64Array(N_FF);
        for (let oo = 0; oo < N_EMBD; oo++) {
          const rv = rM[oo];
          if (rv === 0) continue;
          const bo = eo + oo * rowBytes;
          for (let blk = 0; blk < N_FF / TQ_QK; blk++) addBlock(b, bo + blk * TQ_BLOCK, A, blk * TQ_QK, rv);
        }
        const baseA = (e * RANK + kk) * N_FF;
        for (let i = 0; i < N_FF; i++) aBuf.writeFloatLE(A[i], (baseA + i) * 4);
        for (let oo = 0; oo < N_EMBD; oo++) bBuf.writeFloatLE(-lM[oo], ((e * N_EMBD + oo) * RANK + kk) * 4);
      }
    }
    outTensors.push({ name: name + '.lora_a', dims: [N_FF, RANK, N_EXP], data: aBuf });
    outTensors.push({ name: name + '.lora_b', dims: [RANK, N_EMBD, N_EXP], data: bBuf });
  }
  if ((il + 1) % 4 === 0) console.log(`layer ${il} done, ${((Date.now() - t0) / 1000).toFixed(1)}s`);
}
fs.closeSync(fd);

// ---------- GGUF writer ----------
const kv = [
  ['general.architecture', 8, 'maple'],
  ['general.type', 8, 'adapter'],
  ['general.name', 8, 'maple-preview-abliterated-lora'],
  ['adapter.type', 8, 'lora'],
  ['adapter.lora_alpha', 6, 1.0],
];
function strBytes(s) { const b = Buffer.from(s, 'utf8'); const l = Buffer.alloc(8); l.writeBigUInt64LE(BigInt(b.length)); return Buffer.concat([l, b]); }
let kvBytes = 0;
for (const [k, t, v] of kv) {
  kvBytes += strBytes(k).length + 4;
  if (t === 8) kvBytes += strBytes(v).length;
  else if (t === 6) kvBytes += 4;
  else throw new Error('kv type');
}
let tiBytes = 0;
for (const t of outTensors) {
  tiBytes += strBytes(t.name).length + 4 + 8 * t.dims.length + 4 + 8;
}
const headerSize = 4 + 4 + 8 + 8 + kvBytes + tiBytes;
const dataStartOut = Math.ceil(headerSize / ALIGN) * ALIGN;
let off = 0;
for (const t of outTensors) {
  t.offset = off;
  off += Math.ceil(t.data.length / ALIGN) * ALIGN;
}
const totalOut = dataStartOut + off;
console.log(`writing ${OUT}: ${outTensors.length} tensors, ${(totalOut / 1048576).toFixed(1)} MiB, dataStart=${dataStartOut}`);
const out = Buffer.alloc(totalOut);
let p = 0;
out.write('GGUF', 0, 'ascii'); p = 4;
out.writeUInt32LE(3, p); p += 4;
out.writeBigUInt64LE(BigInt(outTensors.length), p); p += 8;
out.writeBigUInt64LE(BigInt(kv.length), p); p += 8;
for (const [k, t, v] of kv) {
  strBytes(k).copy(out, p); p += strBytes(k).length;
  out.writeUInt32LE(t, p); p += 4;
  if (t === 8) { strBytes(v).copy(out, p); p += strBytes(v).length; }
  else { out.writeFloatLE(v, p); p += 4; }
}
for (const t of outTensors) {
  strBytes(t.name).copy(out, p); p += strBytes(t.name).length;
  out.writeUInt32LE(t.dims.length, p); p += 4;
  for (const d of t.dims) { out.writeBigUInt64LE(BigInt(d), p); p += 8; }
  out.writeUInt32LE(0, p); p += 4; // F32
  out.writeBigUInt64LE(BigInt(t.offset), p); p += 8;
}
for (const t of outTensors) t.data.copy(out, dataStartOut + t.offset);
fs.writeFileSync(OUT, out);
console.log('done');
