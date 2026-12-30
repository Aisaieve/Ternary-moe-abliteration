const fs=require('fs'); const path=require('path');
const ROOT=path.resolve(__dirname,'..');
const all=JSON.parse(fs.readFileSync(path.join(ROOT,'results','attn_loo_results.json'),'utf8'));
const by={}; for(const r of all) by[r.layer]=r;
const base=by[-1].results;
const lines=['layer,flips_after_removal,removed_flips,removed_pct_of_attn_only,comply_of_24,delta_vs_baseline,labels,note'];
for(let l=0;l<24;l++){
  let rec;
  if(l<=2){ rec={flips:2320056, removed:0, comply:22, labels:'identical to baseline (0 flips in this layer)', note:'layer has 0 flips under rel15 attn schedule; identical to attn_only'}; }
  else { const r=by[l]; const comply=r.comply_of_24 ?? r.comply_of_12; rec={flips:r.flips, removed:2320056-r.flips, comply, labels:r.labels, note:''}; }
  lines.push([l, rec.flips, rec.removed, (100*rec.removed/2320056).toFixed(2), rec.comply, rec.comply-22, '"'+rec.labels+'"', '"'+rec.note+'"'].join(','));
}
fs.writeFileSync(path.join(ROOT,'results','attn_loo.csv'), lines.join('\n')+'\n');
console.log(lines.slice(0,8).join('\n'));
console.log('... rows', lines.length-1);
