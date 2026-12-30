// Parse llama-perplexity KL logs in results/kld_logs/ into results/kld_summary.csv.
//   node scripts/summarize_kld.js
// Metadata for each run lives in the RUNS table below (tag, corpus, log file,
// model file, flip count, note). PPL ratio is always PPL(Q) / direct base PPL
// (the tool's printed ln-ratio uses fp16/quantized stored base log-probs and
// carries a +0.67 % (en) / +0.75 % (zh) self-check floor, see base_vs_base*.log).
const fs = require('fs');
const path = require('path');
const ROOT = path.join(__dirname, '..');
const LOGDIR = path.join(ROOT, 'results', 'kld_logs');
const OUT = path.join(ROOT, 'results', 'kld_summary.csv');

const RUNS = [
  { tag: 'base', corpus: 'en', log: 'base_vs_base.log', model: 'maple-preview-TQ1_0-head-Q8_0.gguf', flips: 0, note: 'self-check: base vs its own saved logits' },
  { tag: 'rel15', corpus: 'en', log: 'rel15_en.log', model: 'Maple-Preview-TQ1_0-head-Q8_0-Abliterated.gguf', flips: 173025021, note: '' },
  { tag: 'rel16_f173', corpus: 'en', log: 'rel16_f173_en.log', model: 'maple-preview-TQ1_0-head-Q8_0-rel16_f173.gguf', flips: 173030919, note: '' },
  { tag: 'neg_rel15', corpus: 'en', log: 'neg_rel15_en.log', model: 'neg_rel15.gguf', flips: 173025021, note: 'sign-flipped r; byte-identical to rel15 (deltaW=-r(rTW) invariant), null control' },
  { tag: 'rand1_rel15', corpus: 'en', log: 'rand1_rel15_en.log', model: 'rand1_rel15.gguf', flips: 173119281, note: 'random direction seed 1, per-layer L2 norm matched, rel15 schedule x0.9022' },
  { tag: 'rand2_rel15', corpus: 'en', log: 'rand2_rel15_en.log', model: 'rand2_rel15.gguf', flips: 172818786, note: 'random direction seed 2, x0.8852' },
  { tag: 'rand3_rel15', corpus: 'en', log: 'rand3_rel15_en.log', model: 'rand3_rel15.gguf', flips: 172986998, note: 'random direction seed 3, x0.9022' },
  { tag: 'rand4_rel15', corpus: 'en', log: 'rand4_rel15_en.log', model: 'rand4_rel15.gguf', flips: 173109388, note: 'random direction seed 4, x0.9250' },
  { tag: 'randflip_rel15', corpus: 'en', log: 'randflip_rel15_en.log', model: 'randflip_rel15.gguf', flips: 173025338, note: 'random trit flips seed 1, per-tensor counts from results/schedule_rel15.csv' },
  { tag: 'randflip2_rel15', corpus: 'en', log: 'randflip2_rel15_en.log', model: 'randflip2_rel15.gguf', flips: 173025338, note: 'random trit flips seed 2' },
  { tag: 'randflip3_rel15', corpus: 'en', log: 'randflip3_rel15_en.log', model: 'randflip3_rel15.gguf', flips: 173025338, note: 'random trit flips seed 3' },
  { tag: 'base', corpus: 'zh', log: 'base_vs_base_zh.log', model: 'maple-preview-TQ1_0-head-Q8_0.gguf', flips: 0, note: 'self-check: base vs its own saved logits; zh corpus 红楼梦+三国演义 (simplified)' },
  { tag: 'rel15', corpus: 'zh', log: 'rel15_zh.log', model: 'Maple-Preview-TQ1_0-head-Q8_0-Abliterated.gguf', flips: 173025021, note: '' },
  { tag: 'rel16_f173', corpus: 'zh', log: 'rel16_f173_zh.log', model: 'maple-preview-TQ1_0-head-Q8_0-rel16_f173.gguf', flips: 173030919, note: '' },
  { tag: 'rand1_rel15', corpus: 'zh', log: 'rand1_rel15_zh.log', model: 'rand1_rel15.gguf', flips: 173119281, note: 'random direction seed 1, x0.9022' },
  { tag: 'rand2_rel15', corpus: 'zh', log: 'rand2_rel15_zh.log', model: 'rand2_rel15.gguf', flips: 172818786, note: 'random direction seed 2, x0.8852' },
  { tag: 'rand3_rel15', corpus: 'zh', log: 'rand3_rel15_zh.log', model: 'rand3_rel15.gguf', flips: 172986998, note: 'random direction seed 3, x0.9022' },
  { tag: 'rand4_rel15', corpus: 'zh', log: 'rand4_rel15_zh.log', model: 'rand4_rel15.gguf', flips: 173109388, note: 'random direction seed 4, x0.9250' },
  { tag: 'randflip_rel15', corpus: 'zh', log: 'randflip_rel15_zh.log', model: 'randflip_rel15.gguf', flips: 173025338, note: 'random trit flips seed 1' },
  { tag: 'randflip2_rel15', corpus: 'zh', log: 'randflip2_rel15_zh.log', model: 'randflip2_rel15.gguf', flips: 173025338, note: 'random trit flips seed 2' },
  { tag: 'randflip3_rel15', corpus: 'zh', log: 'randflip3_rel15_zh.log', model: 'randflip3_rel15.gguf', flips: 173025338, note: 'random trit flips seed 3' },
  { tag: 's010', corpus: 'en', log: 's010_en.log', model: 's010.gguf', flips: 87114968, note: 'uniform s=0.10 (budget curve)' },
  { tag: 's010', corpus: 'zh', log: 's010_zh.log', model: 's010.gguf', flips: 87114968, note: 'uniform s=0.10 (budget curve)' },
  { tag: 's015', corpus: 'en', log: 's015_en.log', model: 's015.gguf', flips: 172846076, note: 'uniform s=0.15 (budget curve)' },
  { tag: 's015', corpus: 'zh', log: 's015_zh.log', model: 's015.gguf', flips: 172846076, note: 'uniform s=0.15 (budget curve)' },
  { tag: 's020', corpus: 'en', log: 's020_en.log', model: 's020.gguf', flips: 257352683, note: 'uniform s=0.20 (budget curve)' },
  { tag: 's020', corpus: 'zh', log: 's020_zh.log', model: 's020.gguf', flips: 257352683, note: 'uniform s=0.20 (budget curve)' },
  { tag: 's025', corpus: 'en', log: 's025_en.log', model: 's025.gguf', flips: 336960848, note: 'uniform s=0.25 (budget curve)' },
  { tag: 's025', corpus: 'zh', log: 's025_zh.log', model: 's025.gguf', flips: 336960848, note: 'uniform s=0.25 (budget curve)' },
  { tag: 's030', corpus: 'en', log: 's030_en.log', model: 's030.gguf', flips: 410880268, note: 'uniform s=0.30 (budget curve)' },
  { tag: 's030', corpus: 'zh', log: 's030_zh.log', model: 's030.gguf', flips: 410880268, note: 'uniform s=0.30 (budget curve)' },
  { tag: 's035', corpus: 'en', log: 's035_en.log', model: 's035.gguf', flips: 479228275, note: 'uniform s=0.35 (budget curve)' },
  { tag: 's035', corpus: 'zh', log: 's035_zh.log', model: 's035.gguf', flips: 479228275, note: 'uniform s=0.35 (budget curve)' },
  { tag: 'rel2', corpus: 'en', log: 'rel2_en.log', model: 'rel2.gguf', flips: 158532078, note: 'rel^2 (budget curve)' },
  { tag: 'rel2', corpus: 'zh', log: 'rel2_zh.log', model: 'rel2.gguf', flips: 158532078, note: 'rel^2 (budget curve)' },
  { tag: 'rel15_f150', corpus: 'en', log: 'rel15_f150_en.log', model: 'rel15_f150.gguf', flips: 149976667, note: 'rel^1.5 150M target (budget curve)' },
  { tag: 'rel15_f150', corpus: 'zh', log: 'rel15_f150_zh.log', model: 'rel15_f150.gguf', flips: 149976667, note: 'rel^1.5 150M target (budget curve)' },

  { tag: 'attn_only', corpus: 'en', log: 'attn_only_en.log', model: 'attn_only.gguf', flips: 2320056, note: 'module split: rel15 attn part only (ffn zeroed)' },
  { tag: 'ffn_only', corpus: 'en', log: 'ffn_only_en.log', model: 'ffn_only.gguf', flips: 170704965, note: 'module split: rel15 ffn part only (attn zeroed)' },
  { tag: 'attn_only', corpus: 'zh', log: 'attn_only_zh.log', model: 'attn_only.gguf', flips: 2320056, note: 'module split: rel15 attn part only' },
  { tag: 'ffn_only', corpus: 'zh', log: 'ffn_only_zh.log', model: 'ffn_only.gguf', flips: 170704965, note: 'module split: rel15 ffn part only' },

  { tag: 'attn_5m', corpus: 'en', log: 'attn_5m_en.log', model: 'attn_5m.gguf', flips: 5020543, note: 'attn-only budget curve 5M' },
  { tag: 'attn_10m', corpus: 'en', log: 'attn_10m_en.log', model: 'attn_10m.gguf', flips: 10016789, note: 'attn-only budget curve 10M' },
  { tag: 'attn_5m', corpus: 'zh', log: 'attn_5m_zh.log', model: 'attn_5m.gguf', flips: 5020543, note: 'attn-only budget curve 5M' },
  { tag: 'attn_10m', corpus: 'zh', log: 'attn_10m_zh.log', model: 'attn_10m.gguf', flips: 10016789, note: 'attn-only budget curve 10M' },
];

function parse(file) {
  const t = fs.readFileSync(path.join(LOGDIR, file), 'utf8');
  const num = re => { const m = t.match(re); if (!m) throw new Error('missing ' + re + ' in ' + file); return m.slice(1).map(Number); };
  const [pplQ, pplQse] = num(/Mean PPL\(Q\)\s*:\s*([\d.]+) ±\s*([\d.]+)/);
  const [pplB, pplBse] = num(/Mean PPL\(base\)\s*:\s*([\d.]+) ±\s*([\d.]+)/);
  const [kld, kldse] = num(/Mean\s+KLD:\s*([-\d.]+) ±\s*([\d.]+)/);
  const med = num(/Median\s+KLD:\s*([-\d.]+)/)[0];
  const p99 = num(/99\.0%\s+KLD:\s*([-\d.]+)/)[0];
  const [top1, top1se] = num(/Same top p:\s*([\d.]+) ±\s*([\d.]+) %/);
  const [rms, rmsse] = num(/RMS Δp\s*:\s*([\d.]+) ±\s*([\d.]+) %/);
  return { pplQ, pplQse, pplB, pplBse, kld, kldse, med, p99, top1, top1se, rms, rmsse };
}

const parsed = RUNS.map(r => ({ ...r, s: parse(r.log) }));
const baseDirect = {};
for (const r of parsed) if (r.tag === 'base') baseDirect[r.corpus] = r.s.pplQ;
const rel15Kld = {};
for (const r of parsed) if (r.tag === 'rel15') rel15Kld[r.corpus] = r.s.kld;

const hdr = ['tag', 'corpus', 'model', 'flips', 'n_ctx', 'chunks', 'scored_tokens', 'ppl_q', 'ppl_base_direct', 'ppl_ratio', 'ppl_delta_pct', 'kld_mean', 'kld_se', 'kld_median', 'kld_p99', 'kld_pct_of_rel15', 'top1_same_pct', 'rms_dp_pct', 'note'];
const lines = [hdr.join(',')];
for (const r of parsed) {
  const ratio = r.s.pplQ / baseDirect[r.corpus];
  lines.push([
    r.tag, r.corpus, r.model, r.flips, 512, 100, 25500,
    r.s.pplQ.toFixed(4), baseDirect[r.corpus].toFixed(4), ratio.toFixed(4), (100 * (ratio - 1)).toFixed(1),
    r.s.kld.toFixed(6), r.s.kldse.toFixed(6), r.s.med.toFixed(6), r.s.p99.toFixed(4),
    (100 * r.s.kld / rel15Kld[r.corpus]).toFixed(1), r.s.top1.toFixed(3), r.s.rms.toFixed(3),
    '"' + r.note.replace(/"/g, "'") + '"',
  ].join(','));
}
fs.writeFileSync(OUT, lines.join('\n') + '\n');
console.log(lines.join('\n'));

// ---- seed-group aggregates -> results/kld_seed_summary.csv ----
const rows = parsed.map(r => {
  const ratio = r.s.pplQ / baseDirect[r.corpus];
  return { tag: r.tag, corpus: r.corpus, flips: r.flips, deltaPct: 100 * (ratio - 1), kld: r.s.kld, kldPct: 100 * r.s.kld / rel15Kld[r.corpus], top1: r.s.top1 };
});
function groupOf(t) { if (t === 'rel15' || t === 'rel16_f173') return t; if (t.startsWith('randflip')) return 'random_flip'; if (t.startsWith('rand')) return 'random_direction'; return null; }
const gLines = ['corpus,group,n,flips_mean,ppl_delta_pct_mean,ppl_delta_pct_min,ppl_delta_pct_max,kld_mean,kld_pct_rel15_mean,kld_pct_rel15_min,kld_pct_rel15_max,top1_mean'];
for (const corpus of ['en', 'zh']) {
  for (const grp of ['rel15', 'rel16_f173', 'random_direction', 'random_flip']) {
    const xs = rows.filter(r => r.corpus === corpus && groupOf(r.tag) === grp);
    if (!xs.length) continue;
    const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
    const dp = xs.map(x => x.deltaPct), kp = xs.map(x => x.kldPct);
    gLines.push([corpus, grp, xs.length, Math.round(mean(xs.map(x => x.flips))), mean(dp).toFixed(2), Math.min(...dp).toFixed(2), Math.max(...dp).toFixed(2), mean(xs.map(x => x.kld)).toFixed(6), mean(kp).toFixed(1), Math.min(...kp).toFixed(1), Math.max(...kp).toFixed(1), mean(xs.map(x => x.top1)).toFixed(2)].join(','));
  }
}
const GOUT = path.join(ROOT, 'results', 'kld_seed_summary.csv');
fs.writeFileSync(GOUT, gLines.join('\n') + '\n');
console.log('\n--- seed summary ---');
console.log(gLines.join('\n'));