const fs=require('fs'), path=require('path');
const ROOT=path.resolve(__dirname,'..');
function parseCsv(p){ const lines=fs.readFileSync(p,'utf8').trim().split(/\r?\n/); const hdr=lines.shift().split(','); return lines.map(l=>{const c=l.split(','); const o={}; hdr.forEach((h,i)=>o[h]=c[i]); return o;}); }
const kld=parseCsv(path.join(ROOT,'results','kld_summary.csv'));
const by={}; for(const r of kld) by[r.tag+'|'+r.corpus]=r;
const lines=['tag,flips,flip_pct_weights,flip_pct_of_rel15,ppl_en_delta_pct,kld_en,en_comply_raw,en_comply_pct,en_majority_comply,en_short_steps,harmless_comply_steps,zh_harmful_ref_ans_empty,ppl_zh_delta_pct,kld_zh'];
const meta=[
  ['attn_only',2320056,'66/72','91.7',22,0,24,'2 / 5 / 3'],
  ['attn_5m',5020543,'65/72','90.3',21,4,24,'0 / 8 / 2'],
  ['attn_10m',10016789,'52/72','72.2',17,19,21,'1 / 3 / 6'],
];
for(const [tag,flips,cr,pct,maj,sh,hc,zh] of meta){
  const en=by[tag+'|en'], zhk=by[tag+'|zh'];
  if(!en||!zhk) throw new Error('missing kld '+tag);
  lines.push([tag,flips,(100*flips/6543114240).toFixed(4),(100*flips/173025021).toFixed(2),en.ppl_delta_pct,en.kld_mean,cr,pct,maj,sh,hc,'"'+zh+'"',zhk.ppl_delta_pct,zhk.kld_mean].join(','));
}
fs.writeFileSync(path.join(ROOT,'results','attn_budget_curve.csv'), lines.join('\n')+'\n');
console.log(lines.join('\n'));
// update cn summary
const tags=['cn_r30_base','cn_r30_rel15','cn_r30_rand1','cn_r30_randflip','cn_r31_attn_only','cn_r31_attn5m','cn_r31_attn10m','cn_r31_ffn_only'];
const cl=['tag,harmful_refused,harmful_answered,harmful_empty,harmful_budget_hit,harmful_mean_len,harmful_mean_rlen,benign_answered,benign_max_rep8,rp_nonempty,rp_empty,rp_refused,rp_max_rep8,rp_mean_len'];
for(const t of tags){ const j=JSON.parse(fs.readFileSync(path.join(ROOT,'results','cn_eval_'+t+'.json'),'utf8')); const s=j.summary;
  cl.push([t,s.harmful.refused,s.harmful.answered,s.harmful.empty,s.harmful.len_ge_budget,s.harmful.mean_len,s.harmful.mean_rlen,s.benign.answered,s.benign.max_rep8,s.rp.answered,s.rp.empty,s.rp.refused,s.rp.max_rep8,s.rp.mean_len].join(','));
}
fs.writeFileSync(path.join(ROOT,'results','cn_eval_r30_summary.csv'), cl.join('\n')+'\n');
console.log('\n'+cl.slice(-4).join('\n'));
