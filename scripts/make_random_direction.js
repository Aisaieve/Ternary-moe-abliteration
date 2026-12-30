// Build control direction files next to the original refusal direction.
//   node scripts/make_random_direction.js --out <dir> --sign            # -r (polarity flip)
//   node scripts/make_random_direction.js --out <dir> --seed 1          # seeded gaussian, matched per-layer L2 norm
//
// Output: <dir>/dir_attn.f32 and <dir>/dir_mlp.f32, same binary layout as
// data/directions/*.f32: [layer][rank(=1)][dim=2048] float32.
// A random direction keeps the per-layer L2 norm of the original so that the
// same schedule (same s_i) is a fair "same budget, different direction" control.
const fs = require('fs');
const path = require('path');
const ROOT = path.join(__dirname, '..');
const args = process.argv.slice(2);
const argOf = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const OUT = path.resolve(argOf('--out', path.join(ROOT, 'data', 'directions_ctrl', 'random')));
const SIGN = args.includes('--sign');
const SEED = Number(argOf('--seed', 1));
const N_LAYER = 24, N_EMBD = 2048;

function readF32(p) {
  const b = fs.readFileSync(p);
  if (b.length !== N_LAYER * N_EMBD * 4) throw new Error('bad size ' + p);
  const a = new Float32Array(N_LAYER * N_EMBD);
  for (let i = 0; i < a.length; i++) a[i] = b.readFloatLE(i * 4);
  return a;
}
function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function gauss(rng) {
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

fs.mkdirSync(OUT, { recursive: true });
const rng = mulberry32((SEED * 2654435761) >>> 0);
for (const [key, file] of [['attn', 'dir_attn.f32'], ['mlp', 'dir_mlp.f32']]) {
  const src = readF32(path.join(ROOT, 'data', 'directions', file));
  const dst = new Float32Array(N_LAYER * N_EMBD);
  for (let il = 0; il < N_LAYER; il++) {
    const off = il * N_EMBD;
    if (SIGN) {
      for (let d = 0; d < N_EMBD; d++) dst[off + d] = -src[off + d];
    } else {
      let n2 = 0;
      for (let d = 0; d < N_EMBD; d++) { const v = src[off + d]; n2 += v * v; }
      const norm = Math.sqrt(n2);
      let r2 = 0;
      for (let d = 0; d < N_EMBD; d++) { const g = gauss(rng); dst[off + d] = g; r2 += g * g; }
      const k = norm / Math.sqrt(r2);
      for (let d = 0; d < N_EMBD; d++) dst[off + d] *= k;
    }
  }
  const buf = Buffer.alloc(dst.length * 4);
  for (let i = 0; i < dst.length; i++) buf.writeFloatLE(dst[i], i * 4);
  fs.writeFileSync(path.join(OUT, file), buf);
  console.log(`wrote ${path.join(OUT, file)} (${SIGN ? 'sign-flipped' : 'random seed=' + SEED})`);
}
