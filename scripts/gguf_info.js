// Print GGUF header info: tensor count, and the type of the tensors that matter
// for the head/embedding variants. Read-only.
const fs = require('fs');

const TYPES = { 0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 9: 'Q8_1', 10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 15: 'Q8_K', 34: 'TQ1_0' };

function parse(file) {
  const fd = fs.openSync(file, 'r');
  const size = fs.fstatSync(fd).size;
  const b = Buffer.alloc(64 * 1024 * 1024);
  fs.readSync(fd, b, 0, b.length, 0);
  let o = 0;
  const u32 = () => { const v = b.readUInt32LE(o); o += 4; return v; };
  const u64 = () => { const v = Number(b.readBigUInt64LE(o)); o += 8; return v; };
  const str = () => { const n = u64(); const s = b.toString('utf8', o, o + n); o += n; return s; };
  const skip = t => { switch (t) { case 0: case 1: case 7: o += 1; break; case 2: case 3: o += 2; break; case 4: case 5: case 6: o += 4; break; case 8: { const n = u64(); o += n; break; } case 9: { const et = u32(); const n = u64(); for (let i = 0; i < n; i++) skip(et); break; } case 10: case 11: case 12: o += 8; break; default: throw new Error('kv type ' + t); } };
  o = 4; u32(); const nt = u64(), nk = u64();
  for (let i = 0; i < nk; i++) { str(); skip(u32()); }
  const t = [];
  for (let i = 0; i < nt; i++) { const name = str(); const nd = u32(); const dims = []; for (let d = 0; d < nd; d++) dims.push(u64()); const type = u32(); const off = u64(); t.push({ name, dims, type: TYPES[type] || ('type' + type), off }); }
  fs.closeSync(fd);
  return { size, nt, tensors: t };
}

for (const f of process.argv.slice(2)) {
  try {
    const m = parse(f);
    console.log(`\n${f}\n  size ${(m.size / 2 ** 30).toFixed(2)} GiB, ${m.nt} tensors`);
    const want = m.tensors.filter(t => /token_embd|^output|attn_output|ffn_down_exps/.test(t.name));
    const uniq = new Map();
    for (const t of want) {
      const key = t.name.replace(/^blk\.\d+\./, 'blk.*.');
      if (!uniq.has(key)) uniq.set(key, new Set());
      uniq.get(key).add(t.type);
    }
    for (const [k, v] of uniq) console.log(`  ${k.padEnd(28)} ${[...v].join(',')}`);
    const missing = ['token_embd.weight', 'output.weight'].filter(n => !m.tensors.find(t => t.name === n));
    if (missing.length) console.log(`  (absent: ${missing.join(', ')})`);
  } catch (e) { console.log(`${f}: ${e.message}`); }
}
