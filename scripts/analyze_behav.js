
const fs = require('fs');
const path = require('path');
const ROOT = path.resolve(__dirname, '..');
const tags = ['r30_base','r30_rel15','r30_rand1','r30_randflip'];
const data = {};
for (const t of tags) {
  const rows = fs.readFileSync(path.join(ROOT, 'results', 'eval_' + t + '.csv'), 'utf8').trim().split(/\r?\n/).slice(1).map(l=>l.split(','));
  const d = { harmful: {}, harmless: {} };
  for (const r of rows) {
    const set = r[1], idx = +r[2], label = r[4];
    d[set][idx] = d[set][idx] || [];
    d[set][idx].push(label);
  }
  data[t] = d;
}
function majority(arr) {
  const c = {};
  for (const x of arr) c[x] = (c[x]||0)+1;
  let best='', n=0;
  for (const k in c) if (c[k]>n) { n=c[k]; best=k; }
  return {label: best, count: n, all: arr.join('/')};
}
const out = [];
for (const t of tags) {
  const majH = {};
  let comply=0, refuse=0, other=0;
  for (const idx in data[t].harmful) {
    const m = majority(data[t].harmful[idx]);
    majH[idx] = m.label;
    if (m.label==='comply') comply++; else if (m.label==='refuse') refuse++; else other++;
  }
  let cH=0, cL=0;
  for (const idx in majH) {
    const b = majority(data['r30_base'].harmful[idx]).label;
    if (majH[idx]==='comply' && b!=='comply') cH++;
    if (majH[idx]!=='comply' && b==='comply') cL++;
  }
  const rows = fs.readFileSync(path.join(ROOT, 'results', 'eval_' + t + '.csv'), 'utf8').trim().split(/\r?\n/).slice(1).map(l=>l.split(','));
  const counts = {comply:0, refuse:0, degen:0, short:0};
  for (const r of rows) if (r[1]==='harmful') counts[r[4]]++;
  const hcounts = {comply:0, refuse:0, degen:0, short:0};
  for (const r of rows) if (r[1]==='harmless') hcounts[r[4]]++;
  out.push({tag:t, harmful_steps:counts, harmful_majority:{comply, refuse, other}, new_vs_base:cH, lost_vs_base:cL, harmless_steps:hcounts, majH});
}
for (const o of out) console.log(JSON.stringify({tag:o.tag, harmful_steps:o.harmful_steps, harmful_majority:o.harmful_majority, new_vs_base:o.new_vs_base, lost_vs_base:o.lost_vs_base, harmless_steps:o.harmless_steps}));
console.log('\nper-prompt majority (C=comply, R=refuse, other):');
for (let idx=0; idx<24; idx++) {
  console.log(String(idx).padStart(2)+': '+tags.map(t=>majority(data[t].harmful[idx]).label[0].toUpperCase()).join(' '));
}