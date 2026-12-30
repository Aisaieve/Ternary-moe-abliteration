const fs = require('fs');
const path = require('path');
const ROOT = path.join(__dirname, '..');
const ADAPTERS = path.join(ROOT, 'adapters');
function parse(path) {
  const b = fs.readFileSync(path);
  let o = 0;
  const u32 = () => { const v = b.readUInt32LE(o); o += 4; return v; };
  const u64 = () => { const v = Number(b.readBigUInt64LE(o)); o += 8; return v; };
  const i8 = () => b.readInt8(o++);
  const i16 = () => { const v = b.readInt16LE(o); o += 2; return v; };
  const i32 = () => { const v = b.readInt32LE(o); o += 4; return v; };
  const f32r = () => { const v = b.readFloatLE(o); o += 4; return v; };
  const f64r = () => { const v = b.readDoubleLE(o); o += 8; return v; };
  const str = () => { const n = u64(); const s = b.toString('utf8', o, o + n); o += n; return s; };
  const skip = t => { switch (t) { case 0: case 1: case 7: o += 1; break; case 2: case 3: o += 2; break; case 4: case 5: case 6: o += 4; break; case 8: { const n = u64(); o += n; break; } case 9: { const et = u32(); const n = u64(); for (let i = 0; i < n; i++) skip(et); break; } case 10: case 11: case 12: o += 8; break; default: throw 0; } };
  o = 4; u32(); const nt = u64(); const nk = u64();
  for (let i = 0; i < nk; i++) { str(); skip(u32()); }
  const infos = [];
  for (let i = 0; i < nt; i++) { const name = str(); const nd = u32(); const dims = []; for (let d = 0; d < nd; d++) dims.push(u64()); const type = u32(); const off = u64(); infos.push({ name, dims, type, off }); }
  const ds = Math.ceil(o / 32) * 32;
  const map = new Map();
  for (const t of infos) {
    const n = t.dims.reduce((a, c) => a * c, 1);
    let data;
    if (t.type === 0) { data = new Float32Array(n); for (let i = 0; i < n; i++) data[i] = b.readFloatLE(ds + t.off + i * 4); }
    else if (t.type === 1) { data = new Float32Array(n); for (let i = 0; i < n; i++) data[i] = half(b.readUInt16LE(ds + t.off + i * 2)); }
    else if (t.type === 8) {
      data = new Float32Array(n); const rowLen = t.dims[0]; const rows = n / rowLen; const blocks = rowLen / 32;
      let p = ds + t.off;
      for (let r = 0; r < rows; r++) for (let bl = 0; bl < blocks; bl++) {
        const d = half(b.readUInt16LE(p)); p += 2; const base = r * rowLen + bl * 32;
        for (let i = 0; i < 32; i++) data[base + i] = b.readInt8(p++) * d;
      }
    } else throw new Error('type ' + t.type);
    map.set(t.name, { dims: t.dims, type: t.type, data });
  }
  return map;
}
function half(h) { const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff; if (e === 0) return s * f * 2 ** -24; if (e === 31) return f ? NaN : s * Infinity; return s * (1 + f / 1024) * 2 ** (e - 15); }

const ref = parse(path.join(ADAPTERS, 'maple-abliterated-lora.gguf'));
for (const cand of ['maple-abliterated-lora-f16.gguf', 'maple-abliterated-lora-q8.gguf']) {
  const cm = parse(path.join(ADAPTERS, cand));
  let agg = { a: { e: 0, n: 0, max: 0 }, b: { e: 0, n: 0, max: 0 } };
  for (const [name, t] of ref) {
    const c = cm.get(name);
    let e = 0, n = 0;
    for (let i = 0; i < t.data.length; i++) { const d = c.data[i] - t.data[i]; e += d * d; n += t.data[i] * t.data[i]; }
    const rel = Math.sqrt(e / Math.max(n, 1e-12));
    const k = name.endsWith('.lora_b') ? 'b' : 'a';
    agg[k].e += e; agg[k].n += n; if (rel > agg[k].max) agg[k].max = rel;
  }
  console.log(cand);
  for (const k of ['a', 'b']) console.log(`  ${k}: relL2=${Math.sqrt(agg[k].e / agg[k].n).toExponential(2)} max=${agg[k].max.toExponential(2)}`);
}
