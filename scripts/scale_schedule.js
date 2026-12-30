const fs=require('fs');
const [inp, alphaS, name, out] = process.argv.slice(2);
const s=JSON.parse(fs.readFileSync(inp,'utf8'));
const a=Number(alphaS);
const r={name, attn:s.attn.map(x=>+(x*a).toFixed(4)), ffn:s.ffn.map(x=>+(x*a).toFixed(4))};
fs.writeFileSync(out, JSON.stringify(r,null,1));
console.log('wrote',out,r.attn[20],r.ffn[20]);
