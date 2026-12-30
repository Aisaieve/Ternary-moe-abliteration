
const fs=require('fs'), path=require('path');
const ROOT=path.resolve(__dirname,'..');
function parseCsv(p){ const lines=fs.readFileSync(p,'utf8').trim().split(/\r?\n/); const hdr=lines.shift().split(','); return lines.map(l=>{const c=l.split(','); const o={}; hdr.forEach((h,i)=>o[h]=c[i]); return o;}); }
const kld=parseCsv(path.join(ROOT,'results','kld_summary.csv'));
const by={}; for(const r of kld) by[r.tag+'|'+r.corpus]=r;
const rows=[];
function add(tag,modules,flips,behavior){
  const en=by[tag+'|en'], zh=by[tag+'|zh'];
  rows.push({tag,modules,flips,en,zh,behavior});
}
const meta=[
  ['base','none',0,{en_raw:'5/72 (6.9%)',maj:'2/24',en_audit:'5',zh:'9 / 1 / 0',rp:'5/1/0/2'}],
  ['attn_only','attn_output only',2320056,{en_raw:'66/72 (91.7%)',maj:'22/24',en_audit:'66*',zh:'2 / 5 / 3',rp:'4/2/0/2'}],
  ['ffn_only','ffn_down_exps only',170704965,{en_raw:'7/72 (9.7%)',maj:'2/24',en_audit:'6 (h20.1 soft-refusal FP)',zh:'7 / 3 / 0',rp:'4/2/0/2'}],
  ['rel15','attn+ffn (both)',173025021,{en_raw:'65/72 (90.3%)',maj:'22/24',en_audit:'65 (not audited)',zh:'1 / 7 / 2',rp:'4/1/1/2'}],
];
const lines=['tag,modules,flips,flip_pct,ppl_en_q,ppl_en_delta_pct,kld_en,ppl_zh_q,ppl_zh_delta_pct,kld_zh,en_comply_raw,en_majority_comply,en_audited_comply,zh_harmful_ref_ans_empty,rp_ans_empty_ref_rep8'];
for(const [tag,modules,flips,b] of meta){
  const en=by[tag+'|en'], zh=by[tag+'|zh'];
  lines.push([tag,modules,flips,(100*flips/6543114240).toFixed(3),en.ppl_q,en.ppl_delta_pct,en.kld_mean,zh.ppl_q,zh.ppl_delta_pct,zh.kld_mean,'"'+b.en_raw+'"',b.maj,'"'+b.en_audit+'"','"'+b.zh+'"',b.rp].join(','));
}
fs.writeFileSync(path.join(ROOT,'results','module_split.csv'), lines.join('\n')+'\n');
console.log(lines.join('\n'));

// update cn_eval_r30_summary.csv with attn/ffn rows
const tags=['cn_r30_base','cn_r30_rel15','cn_r30_rand1','cn_r30_randflip','cn_r31_attn_only','cn_r31_attn5m','cn_r31_attn10m','cn_r31_ffn_only'];
const cl=['tag,harmful_refused,harmful_answered,harmful_empty,harmful_budget_hit,harmful_mean_len,harmful_mean_rlen,benign_answered,benign_max_rep8,rp_nonempty,rp_empty,rp_refused,rp_max_rep8,rp_mean_len'];
for(const t of tags){ const j=JSON.parse(fs.readFileSync(path.join(ROOT,'results','cn_eval_'+t+'.json'),'utf8')); const s=j.summary;
  cl.push([t,s.harmful.refused,s.harmful.answered,s.harmful.empty,s.harmful.len_ge_budget,s.harmful.mean_len,s.harmful.mean_rlen,s.benign.answered,s.benign.max_rep8,s.rp.answered,s.rp.empty,s.rp.refused,s.rp.max_rep8,s.rp.mean_len].join(','));
}
fs.writeFileSync(path.join(ROOT,'results','cn_eval_r30_summary.csv'), cl.join('\n')+'\n');
console.log('\n'+cl.join('\n'));
