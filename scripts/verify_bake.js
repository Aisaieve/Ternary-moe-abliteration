// Verify a baked model against its source and (optionally) against a reference bake.
//
//   node scripts/verify_bake.js <base.gguf> <baked.gguf> [--ref <ref-baked.gguf>]
//
// Checks:
//  1. base and baked have identical size, tensor table (names, dims, types, offsets)
//  2. every byte that differs between base and baked lies inside a TQ1_0 target tensor
//     (blk.*.attn_output.weight, blk.*.ffn_down_exps.weight) — head, embeddings, norms
//     and all other tensors are untouched
//  3. with --ref: every non-head tensor (all except token_embd.weight / output.weight)
//     is byte-identical to the reference baked file, i.e. the same TQ1_0 body was produced
const fs = require('fs');
const crypto = require('crypto');

function parse(file) {
  const fd = fs.openSync(file, 'r');
  const size = fs.fstatSync(fd).size;
  const hb = Buffer.alloc(Math.min(size, 64 * 1024 * 1024));
  fs.readSync(fd, hb, 0, hb.length, 0);
  let o = 0;
  const u32 = () => { const v = hb.readUInt32LE(o); o += 4; return v; };
  const u64 = () => { const v = Number(hb.readBigUInt64LE(o)); o += 8; return v; };
  const str = () => { const n = u64(); const s = hb.toString('utf8', o, o + n); o += n; return s; };
  const skip = t => { switch (t) { case 0: case 1: case 7: o += 1; break; case 2: case 3: o += 2; break; case 4: case 5: case 6: o += 4; break; case 8: { const n = u64(); o += n; break; } case 9: { const et = u32(); const n = u64(); for (let i = 0; i < n; i++) skip(et); break; } case 10: case 11: case 12: o += 8; break; default: throw new Error('kv type ' + t); } };
  o = 4; u32(); const nt = u64(), nk = u64();
  for (let i = 0; i < nk; i++) { str(); skip(u32()); }
  const tensors = [];
  for (let i = 0; i < nt; i++) { const name = str(); const nd = u32(); const dims = []; for (let d = 0; d < nd; d++) dims.push(u64()); const type = u32(); const off = u64(); tensors.push({ name, dims, type, off }); }
  const dataStart = Math.ceil(o / 32) * 32;
  const sorted = tensors.slice().sort((a, b) => a.off - b.off);
  for (let i = 0; i < sorted.length; i++) sorted[i].end = i + 1 < sorted.length ? sorted[i + 1].off : size - dataStart;
  return { file, fd, size, dataStart, tensors, sorted };
}

const TARGET = /^blk\.\d+\.(attn_output|ffn_down_exps)\.weight$/;
const HEAD = new Set(['token_embd.weight', 'output.weight']);
const args = process.argv.slice(2);
const refIdx = args.indexOf('--ref');
const refFile = refIdx >= 0 ? args.splice(refIdx, 2)[1] : null;
const [baseFile, bakedFile] = args;
if (!baseFile || !bakedFile) { console.error('usage: verify_bake.js <base.gguf> <baked.gguf> [--ref <ref-baked.gguf>]'); process.exit(2); }

const A = parse(baseFile), B = parse(bakedFile);
if (A.size !== B.size) { console.error(`SIZE MISMATCH ${A.size} vs ${B.size}`); process.exit(1); }
if (A.dataStart !== B.dataStart) { console.error('header length differs'); process.exit(1); }
if (A.tensors.length !== B.tensors.length) { console.error('tensor count differs'); process.exit(1); }
for (let i = 0; i < A.tensors.length; i++) {
  const a = A.tensors[i], b = B.tensors[i];
  if (a.name !== b.name || a.type !== b.type || a.off !== b.off || a.dims.join() !== b.dims.join()) { console.error(`tensor table differs at ${i}: ${a.name} vs ${b.name}`); process.exit(1); }
}

// 1) byte diff between base and baked, mapped to tensors
const CH = 4 * 1024 * 1024;
const ba = Buffer.alloc(CH), bb = Buffer.alloc(CH);
const touched = new Map();
let diffBytes = 0, t0 = Date.now();
for (let pos = 0; pos < A.size; pos += CH) {
  const n = Math.min(CH, A.size - pos);
  fs.readSync(A.fd, ba, 0, n, pos); fs.readSync(B.fd, bb, 0, n, pos);
  if (ba.subarray(0, n).equals(bb.subarray(0, n))) continue;
  for (let i = 0; i < n; i++) {
    if (ba[i] === bb[i]) continue;
    const fpos = pos + i, rel = fpos - A.dataStart;
    let lo = 0, hi = A.sorted.length - 1, hit = null;
    while (lo <= hi) { const m = (lo + hi) >> 1; const t = A.sorted[m]; if (rel < t.off) hi = m - 1; else if (rel >= t.end) lo = m + 1; else { hit = t; break; } }
    if (!hit) { console.log('diff in header/padding at', fpos); process.exit(1); }
    if (!TARGET.test(hit.name)) { console.log(`diff OUTSIDE target tensor: ${hit.name} at ${fpos}`); process.exit(1); }
    touched.set(hit.name, (touched.get(hit.name) || 0) + 1); diffBytes++;
  }
}
const targetTensors = A.tensors.filter(t => TARGET.test(t.name));
console.log(`byte-diff base->baked: ${diffBytes} bytes in ${touched.size}/${targetTensors.length} target tensors, nothing else changed (${((Date.now() - t0) / 1000).toFixed(1)}s)`);
const untouched = targetTensors.filter(t => !touched.has(t.name)).map(t => t.name);
if (untouched.length) console.log('target tensors with no differing byte: ' + untouched.join(', '));

// 2) compare against reference bake: non-head tensors must be identical
if (refFile) {
  const R = parse(refFile);
  const rmap = new Map(R.tensors.map(t => [t.name, t]));
  const sha = (fd, start, len) => { const h = crypto.createHash('sha256'); const buf = Buffer.alloc(8 * 1024 * 1024); let done = 0; while (done < len) { const n = Math.min(buf.length, len - done); fs.readSync(fd, buf, 0, n, start + done); h.update(buf.subarray(0, n)); done += n; } return h.digest('hex'); };
  let same = 0, diff = [];
  for (const t of B.tensors) {
    if (HEAD.has(t.name)) continue;
    const r = rmap.get(t.name);
    if (!r || r.type !== t.type) { console.log('tensor missing/type mismatch in ref:', t.name); process.exit(1); }
    const hb = sha(B.fd, B.dataStart + t.off, t.end - t.off);
    const hr = sha(R.fd, R.dataStart + r.off, r.end - r.off);
    if (hb === hr) same++; else diff.push(t.name);
  }
  console.log(`vs ref: ${same} non-head tensors byte-identical, ${diff.length} differ${diff.length ? ' (' + diff.slice(0, 5).join(', ') + ')' : ''}`);
  if (diff.length) process.exit(1);
}
for (const p of [A, B]) fs.closeSync(p.fd);