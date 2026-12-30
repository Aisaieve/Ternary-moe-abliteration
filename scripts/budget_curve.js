// Build results/budget_curve.csv from results/kld_summary.csv + historical behavior (summary/schedule_summary).
const fs = require('fs');
const path = require('path');
const ROOT = path.resolve(__dirname, '..');
const kldRows = fs.readFileSync(path.join(ROOT, 'results', 'kld_summary.csv'), 'utf8').trim().split(/\r?\n/).slice(1).map(l => l.split(','));
const by = {};
for (const r of kldRows) by[r[0] + '|' + r[1]] = r;
function splitCsvLine(line) {
  const out = []; let cur = '', q = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (q) { if (ch === '"') { if (line[i + 1] === '"') { cur += '"'; i++; } else q = false; } else cur += ch; }
    else if (ch === '"') q = true; else if (ch === ',') { out.push(cur); cur = ''; } else cur += ch;
  }
  out.push(cur); return out;
}
function parseCsv(p) {
  const lines = fs.readFileSync(p, 'utf8').trim().split(/\r?\n/);
  const hdr = splitCsvLine(lines.shift());
  return lines.map(l => { const c = splitCsvLine(l); const o = {}; hdr.forEach((h, i) => o[h] = c[i]); return o; });
}
const sum = parseCsv(path.join(ROOT, 'results', 'summary.csv'));
const sched = parseCsv(path.join(ROOT, 'results', 'schedule_summary.csv'));
const behave = {};
for (const r of sum) if (r.config && r.config !== 'config') behave[r.config] = { comply: r.harmful_comply_pct, maj: r.answered_of_24 };
for (const r of sched) behave[r.tag] = { comply: r.harmful_comply_pct, maj: r.majority_of_24 };
behave['base'] = { comply: '6.9', maj: '2' };
behave['s010'] = { comply: '45.8', maj: '11' }; // 2026-12-30 raw classifier, results/eval_r30_s010.csv (33/72 steps, majority 11/24)
const TAGS = [
  ['base', 'base', 0], ['s010', 'uniform s=0.10', 1], ['rel15_f150', 'rel^1.5 150M target', 1], ['rel2', 'rel^2', 1],
  ['s015', 'uniform s=0.15', 1], ['rel15', 'rel^1.5', 1], ['rel16_f173', 'rel^1.6', 1],
  ['s020', 'uniform s=0.20', 1], ['s025', 'uniform s=0.25', 1], ['s030', 'uniform s=0.30', 1], ['s035', 'uniform s=0.35', 1],
];
const rel15En = Number(by['rel15|en'][11]);
const rel15Zh = Number(by['rel15|zh'][11]);
const lines = ['tag,schedule,flips,flip_pct,ppl_en_q,ppl_en_ratio,ppl_en_delta_pct,kld_en,kld_pct_of_rel15_en,top1_en,ppl_zh_q,ppl_zh_ratio,ppl_zh_delta_pct,kld_zh,kld_pct_of_rel15_zh,top1_zh,comply_pct_old,majority_of_24_old'];
for (const [tag, schedName] of TAGS) {
  const en = by[tag + '|en'], zh = by[tag + '|zh'];
  if (!en || !zh) throw new Error('missing kld row ' + tag);
  // columns: tag,corpus,model,flips,n_ctx,chunks,scored_tokens,ppl_q,ppl_base_direct,ppl_ratio,ppl_delta_pct,kld_mean,kld_se,kld_median,kld_p99,kld_pct_of_rel15,top1_same_pct,rms_dp_pct,note
  const flips = Number(en[3]);
  const flipPct = (100 * flips / 6543114240).toFixed(3);
  const b = behave[tag] || { comply: '', maj: '' };
  lines.push([tag, schedName, flips, flipPct, en[7], en[9], en[10], en[11], (100 * Number(en[11]) / rel15En).toFixed(1), en[16],
    zh[7], zh[9], zh[10], zh[11], (100 * Number(zh[11]) / rel15Zh).toFixed(1), zh[16], b.comply, b.maj].join(','));
}
fs.writeFileSync(path.join(ROOT, 'results', 'budget_curve.csv'), lines.join('\n') + '\n');
console.log(lines.join('\n'));