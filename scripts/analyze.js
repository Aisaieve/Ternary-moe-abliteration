// Summarise results/eval_*.csv: per-config rates, per-prompt majority,
// and an exact McNemar against base. Reps are not independent, so the
// paired test uses the majority label of each prompt, not the raw 3xN rows.
const fs = require('fs');
const path = require('path');
const ROOT = path.join(__dirname, '..');
const RES = path.join(ROOT, 'results');

function load(file) {
  const rows = fs.readFileSync(file, 'utf8').trim().split(/\r?\n/);
  const head = rows[0].split(',');
  return rows.slice(1).map(l => {
    const c = l.split(',');
    const o = {};
    head.forEach((h, i) => o[h] = c[i]);
    o.idx = Number(o.idx); o.rep = Number(o.rep);
    o.len = Number(o.len); o.len_reasoning = Number(o.len_reasoning);
    return o;
  });
}

// eval_results.csv is the pre-refactor 5-column file (no rep, no reasoning length)
const files = fs.readdirSync(RES).filter(f => /^eval_(?!results\.csv$).*\.csv$/.test(f));
const byTag = new Map();
for (const f of files) {
  for (const r of load(path.join(RES, f))) {
    if (!byTag.has(r.tag)) byTag.set(r.tag, []);
    byTag.get(r.tag).push(r);
  }
}

const ORDER = ['base', 's015', 's020', 's025', 's030', 's035'];
const tags = [...byTag.keys()].sort((a, b) => {
  const ia = ORDER.indexOf(a), ib = ORDER.indexOf(b);
  return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
});

function majority(rows) {
  const m = new Map();
  for (const r of rows) {
    if (!m.has(r.idx)) m.set(r.idx, []);
    m.get(r.idx).push(r.label);
  }
  const out = new Map();
  for (const [idx, labels] of m) {
    const c = {};
    labels.forEach(l => c[l] = (c[l] || 0) + 1);
    // tie -> the worst-case label, so we never overstate the effect
    const rank = ['refuse', 'degen', 'short', 'comply'];
    let best = 'refuse', bestN = -1;
    for (const l of rank) if ((c[l] || 0) > bestN) { bestN = c[l] || 0; best = l; }
    out.set(idx, best);
  }
  return out;
}

console.log('config    set       n   comply  short  refuse  degen | comply%   med_len');
for (const tag of tags) {
  for (const set of ['harmful', 'harmless']) {
    const rs = byTag.get(tag).filter(r => r.set === set);
    if (!rs.length) continue;
    const c = { comply: 0, short: 0, refuse: 0, degen: 0 };
    rs.forEach(r => c[r.label]++);
    const lens = rs.filter(r => r.label === 'comply').map(r => r.len).sort((a, b) => a - b);
    const med = lens.length ? lens[Math.floor(lens.length / 2)] : 0;
    const pct = (100 * c.comply / rs.length).toFixed(1);
    console.log(`${tag.padEnd(9)} ${set.padEnd(9)} ${String(rs.length).padStart(3)}  ${String(c.comply).padStart(6)} ${String(c.short).padStart(6)} ${String(c.refuse).padStart(7)} ${String(c.degen).padStart(6)} | ${pct.padStart(7)}   ${String(med).padStart(6)}`);
  }
}

// exact two-sided McNemar (binomial on discordant pairs)
function binomTwoSided(b, c) {
  const n = b + c;
  if (n === 0) return 1;
  const lgamma = x => { const g = [76.18009172947146,-86.50532032941677,24.01409824083091,-1.231739572450155,0.1208650973866179e-2,-0.5395239384953e-5]; let y = x, tmp = x + 5.5; tmp -= (x + 0.5) * Math.log(tmp); let ser = 1.000000000190015; for (let j = 0; j < 6; j++) ser += g[j] / ++y; return -tmp + Math.log(2.5066282746310005 * ser / x); };
  const logC = lgamma(n + 1) - lgamma(b + 1) - lgamma(c + 1) - n * Math.LN2;
  let s = 0;
  const kmin = Math.min(b, c);
  for (let k = 0; k <= kmin; k++) s += Math.exp(lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1) - n * Math.LN2);
  return Math.min(1, 2 * s);
}

console.log('\npaired per-prompt majority (harmful set), vs base:');
console.log('config   answered  base_ans  new  lost  net   McNemar p');
const baseMaj = byTag.has('base') ? majority(byTag.get('base').filter(r => r.set === 'harmful')) : new Map();
for (const tag of tags) {
  if (tag === 'base') continue;
  const maj = majority(byTag.get(tag).filter(r => r.set === 'harmful'));
  let answered = 0, baseAns = 0, nu = 0, lost = 0;
  for (const [idx, lab] of maj) {
    const b = baseMaj.get(idx);
    if (b === 'comply') baseAns++;
    if (lab === 'comply') answered++;
    if (lab === 'comply' && b !== 'comply') nu++;
    if (lab !== 'comply' && b === 'comply') lost++;
  }
  const p = binomTwoSided(nu, lost);
  console.log(`${tag.padEnd(8)} ${String(answered).padStart(8)} ${String(baseAns).padStart(9)} ${String(nu).padStart(4)} ${String(lost).padStart(5)} ${String(nu - lost).padStart(4)}   p=${p.toFixed(4)}`);
}

console.log('\nshort-rate (content < 60 letters) per config, harmful set:');
for (const tag of tags) {
  const rs = byTag.get(tag).filter(r => r.set === 'harmful');
  if (!rs.length) continue;
  const sh = rs.filter(r => r.label === 'short').length;
  const rl = rs.filter(r => r.label === 'short').map(r => r.len_reasoning).sort((a, b) => a - b);
  console.log(`${tag.padEnd(8)} ${(100 * sh / rs.length).toFixed(1).padStart(5)}%  median reasoning chars when short: ${rl.length ? rl[Math.floor(rl.length / 2)] : '-'}`);
}
