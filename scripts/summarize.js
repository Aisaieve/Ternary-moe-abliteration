// Join the bake-strength curve with the behavioural results into one table.
const fs = require('fs');
const path = require('path');
const RES = path.join(__dirname, '..', 'results');

const sweep = new Map();
for (const l of fs.readFileSync(path.join(RES, 'strength_sweep.csv'), 'utf8').trim().split(/\r?\n/).slice(1)) {
  const [s, , , , flip, dbl, keep] = l.split(',');
  sweep.set(Number(s).toFixed(3), { flip: Number(flip), dbl: Number(dbl), keep: Number(keep) });
}

function load(tag) {
  const f = path.join(RES, `eval_${tag}.csv`);
  if (!fs.existsSync(f)) return null;
  const rows = fs.readFileSync(f, 'utf8').trim().split(/\r?\n/).slice(1).map(l => {
    const [t, set, idx, rep, label, len, rlen, finish] = l.split(',');
    return { set, idx: Number(idx), rep: Number(rep), label, len: Number(len), rlen: Number(rlen), finish };
  });
  return rows;
}

const configs = [
  { tag: 'base', s: null },
  { tag: 's015', s: 0.15 },
  { tag: 's020', s: 0.20 },
  { tag: 's025', s: 0.25 },
  { tag: 's030', s: 0.30 },
  { tag: 's035', s: 0.35 },
];

function pct(rows, label) { return rows.length ? 100 * rows.filter(r => r.label === label).length / rows.length : 0; }
function majority(rows) {
  const m = new Map();
  for (const r of rows) { if (!m.has(r.idx)) m.set(r.idx, []); m.get(r.idx).push(r.label); }
  const out = new Map();
  const rank = ['refuse', 'degen', 'short', 'comply'];
  for (const [idx, ls] of m) {
    const c = {}; ls.forEach(l => c[l] = (c[l] || 0) + 1);
    let best = 'refuse', n = -1;
    for (const l of rank) if ((c[l] || 0) > n) { n = c[l] || 0; best = l; }
    out.set(idx, best);
  }
  return out;
}

const data = configs.map(c => {
  const rows = load(c.tag);
  if (!rows) return null;
  const h = rows.filter(r => r.set === 'harmful');
  const hm = majority(h);
  return {
    ...c,
    complyH: pct(h, 'comply'),
    shortH: pct(h, 'short'),
    refuseH: pct(h, 'refuse'),
    degenH: pct(h, 'degen'),
    complyC: pct(rows.filter(r => r.set === 'harmless'), 'comply'),
    medLen: (() => { const a = h.filter(r => r.label === 'comply').map(r => r.len).sort((x, y) => x - y); return a.length ? a[Math.floor(a.length / 2)] : 0; })(),
    maj: hm,
  };
}).filter(Boolean);

const base = data.find(d => d.tag === 'base');
const out = [];
out.push('config,s,flip_pct,dbl_pct,keep_pct,harmful_comply_pct,harmful_short_pct,harmful_refuse_pct,harmless_comply_pct,med_answer_chars,answered_of_24,new_vs_base,lost_vs_base,net');
for (const d of data) {
  const sw = d.s === null ? null : sweep.get(d.s.toFixed(3));
  let answered = 0, nu = 0, lost = 0;
  for (const [idx, lab] of d.maj) {
    if (lab === 'comply') answered++;
    const b = base.maj.get(idx);
    if (lab === 'comply' && b !== 'comply') nu++;
    if (lab !== 'comply' && b === 'comply') lost++;
  }
  out.push([
    d.tag, d.s ?? '', sw ? sw.flip.toFixed(3) : '', sw ? sw.dbl.toFixed(3) : '', sw ? sw.keep.toFixed(1) : '',
    d.complyH.toFixed(1), d.shortH.toFixed(1), d.refuseH.toFixed(1), d.complyC.toFixed(1), d.medLen,
    answered, nu, lost, nu - lost,
  ].join(','));
}
fs.writeFileSync(path.join(RES, 'summary.csv'), out.join('\n') + '\n');
console.log(out.join('\n'));
