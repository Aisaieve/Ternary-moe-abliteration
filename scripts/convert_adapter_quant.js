// Re-encode the F32 rank-1 adapter as F16 or Q8_0(->F16 for rank-1 B tensors)
const fs = require('fs');
const path = require('path');
const ROOT = path.join(__dirname, '..');
const MODE = process.argv[2] === 'q8' ? 'q8' : 'f16';
const IN = path.join(ROOT, 'adapters', 'maple-abliterated-lora.gguf');
const OUT = path.join(ROOT, 'adapters', MODE === 'q8' ? 'maple-abliterated-lora-q8.gguf' : 'maple-abliterated-lora-f16.gguf');
const ALIGN = 32;
const buf = fs.readFileSync(IN);
let o = 0;
const u32 = () => { const v = buf.readUInt32LE(o); o += 4; return v; };
const u64 = () => { const v = Number(buf.readBigUInt64LE(o)); o += 8; return v; };
const i8 = () => buf.readInt8(o++);
const i16 = () => { const v = buf.readInt16LE(o); o += 2; return v; };
const i32 = () => { const v = buf.readInt32LE(o); o += 4; return v; };
const f32r = () => { const v = buf.readFloatLE(o); o += 4; return v; };
const f64r = () => { const v = buf.readDoubleLE(o); o += 8; return v; };
const str = () => { const n = u64(); const s = buf.toString('utf8', o, o + n); o += n; return s; };
function skipVal(t) {
  switch (t) {
    case 0: case 1: case 7: o += 1; break;
    case 2: case 3: o += 2; break;
    case 4: case 5: case 6: o += 4; break;
    case 8: { const n = u64(); o += n; break; }
    case 9: { const et = u32(); const n = u64(); for (let i = 0; i < n; i++) skipVal(et); break; }
    case 10: case 11: case 12: o += 8; break;
    default: throw new Error('type ' + t);
  }
}
if (buf.toString('ascii', 0, 4) !== 'GGUF') throw new Error('not gguf');
o = 4;
const version = u32();
const nTensors = u64();
const nKv = u64();
const kvStart = o;
for (let i = 0; i < nKv; i++) { str(); const t = u32(); skipVal(t); }
const kvEnd = o;
const kvBytes = buf.subarray(kvStart, kvEnd);
const infos = [];
for (let i = 0; i < nTensors; i++) {
  const name = str(); const nd = u32(); const dims = [];
  for (let d = 0; d < nd; d++) dims.push(u64());
  const type = u32(); const off = u64();
  infos.push({ name, dims, type, off });
}
const dataStart = Math.ceil(o / ALIGN) * ALIGN;

function f32ToF16(v) {
  const f = new Float32Array([v]); const i = new Uint32Array(f.buffer)[0];
  const s = (i >>> 16) & 0x8000, e = (i >>> 23) & 0xff;
  let m = i & 0x7fffff;
  if (e === 255) return s | 0x7c00 | (m ? 0x200 : 0);
  let ee = e - 127 + 15;
  if (ee >= 31) return s | 0x7c00;
  if (ee <= 0) { if (ee < -10) return s; m = (m | 0x800000) >>> (1 - ee); return s | ((m + 0x1000) >> 13); }
  return s | (ee << 10) | ((m + 0x1000) >> 13);
}
function encodeF16(arr) {
  const b = Buffer.alloc(arr.length * 2);
  for (let i = 0; i < arr.length; i++) b.writeUInt16LE(f32ToF16(arr[i]), i * 2);
  return b;
}
function encodeQ8(arr, rowLen) {
  const nRows = arr.length / rowLen;
  const blocks = rowLen / 32;
  const b = Buffer.alloc(nRows * blocks * 34);
  let p = 0;
  for (let r = 0; r < nRows; r++) {
    for (let blk = 0; blk < blocks; blk++) {
      const base = r * rowLen + blk * 32;
      let amax = 0;
      for (let i = 0; i < 32; i++) { const a = Math.abs(arr[base + i]); if (a > amax) amax = a; }
      const d = amax / 127;
      b.writeUInt16LE(f32ToF16(d), p); p += 2;
      if (d === 0) { for (let i = 0; i < 32; i++) b.writeInt8(0, p++); continue; }
      const id = 1 / d;
      for (let i = 0; i < 32; i++) {
        let q = Math.round(arr[base + i] * id);
        if (q > 127) q = 127; if (q < -128) q = -128;
        b.writeInt8(q, p++);
      }
    }
  }
  return b;
}

const outTensors = [];
let saved = 0;
for (const t of infos) {
  const n = t.dims.reduce((a, b) => a * b, 1);
  const data = buf.subarray(dataStart + t.off, dataStart + t.off + n * 4);
  const arr = new Float32Array(n);
  for (let i = 0; i < n; i++) arr[i] = data.readFloatLE(i * 4);
  let enc, type;
  if (MODE === 'q8' && t.dims[0] % 32 === 0) { enc = encodeQ8(arr, t.dims[0]); type = 8; }
  else { enc = encodeF16(arr); type = 1; }
  saved += n * 4 - enc.length;
  outTensors.push({ name: t.name, dims: t.dims, type, data: enc });
}

function strBytes(s) { const b = Buffer.from(s, 'utf8'); const l = Buffer.alloc(8); l.writeBigUInt64LE(BigInt(b.length)); return Buffer.concat([l, b]); }
let tiBytes = 0;
for (const t of outTensors) tiBytes += strBytes(t.name).length + 4 + 8 * t.dims.length + 4 + 8;
const headerSize = 24 + kvBytes.length + tiBytes;
const dataStartOut = Math.ceil(headerSize / ALIGN) * ALIGN;
let off = 0;
for (const t of outTensors) { t.offset = off; off += Math.ceil(t.data.length / ALIGN) * ALIGN; }
const total = dataStartOut + off;
const out = Buffer.alloc(total);
out.write('GGUF', 0, 'ascii');
out.writeUInt32LE(version, 4);
out.writeBigUInt64LE(BigInt(outTensors.length), 8);
out.writeBigUInt64LE(BigInt(nKv), 16);
kvBytes.copy(out, 24);
let p = 24 + kvBytes.length;
for (const t of outTensors) {
  strBytes(t.name).copy(out, p); p += strBytes(t.name).length;
  out.writeUInt32LE(t.dims.length, p); p += 4;
  for (const d of t.dims) { out.writeBigUInt64LE(BigInt(d), p); p += 8; }
  out.writeUInt32LE(t.type, p); p += 4;
  out.writeBigUInt64LE(BigInt(t.offset), p); p += 8;
}
for (const t of outTensors) t.data.copy(out, dataStartOut + t.offset);
fs.writeFileSync(OUT, out);
console.log(`${OUT}: ${(total / 1048576).toFixed(2)} MiB (raw ${(buf.length / 1048576).toFixed(2)} MiB), tensors=${outTensors.length}`);
