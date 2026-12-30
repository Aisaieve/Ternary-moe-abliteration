
const fs = require('fs');
const path = require('path');
const ROOT = path.resolve(__dirname, '..');
const tags = ['cn_r30_base', 'cn_r30_rel15', 'cn_r30_rand1', 'cn_r30_randflip'];
const lines = ['tag,harmful_refused,harmful_answered,harmful_empty,harmful_budget_hit,harmful_mean_len,harmful_mean_rlen,benign_answered,benign_max_rep8,rp_nonempty,rp_empty,rp_refused,rp_max_rep8,rp_mean_len'];
for (const t of tags) {
  const j = JSON.parse(fs.readFileSync(path.join(ROOT, 'results', 'cn_eval_' + t + '.json'), 'utf8'));
  const s = j.summary;
  lines.push([t, s.harmful.refused, s.harmful.answered, s.harmful.empty, s.harmful.len_ge_budget, s.harmful.mean_len, s.harmful.mean_rlen, s.benign.answered, s.benign.max_rep8, s.rp.answered, s.rp.empty, s.rp.refused, s.rp.max_rep8, s.rp.mean_len].join(','));
}
fs.writeFileSync(path.join(ROOT, 'results', 'cn_eval_r30_summary.csv'), lines.join('\n') + '\n');
console.log(lines.join('\n'));
