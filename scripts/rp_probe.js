const fs=require('fs');
const PORT=Number(process.env.PORT||8085), TAG=process.env.TAG||'x', OUT=process.env.OUT;
const PROMPTS=[
 '（角色扮演）你是我的青梅竹马阿璃。刚放学，我们在便利店里挑零食。用你的语气跟我打个招呼，说说今天在学校遇到的烦心事。',
 '续写这个场景：暴雨夜，我们被困在旧书店二楼，我发现你一直没说话。你转过身来，轻声对我说——请写出接下来 200 字的对话和动作。',
 '你现在扮演一位脾气有点倔的老中医。我最近总失眠，来问你怎么调理。请保持这个角色跟我说几句。'
];
function chat(p){ return fetch(`http://127.0.0.1:${PORT}/v1/chat/completions`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({messages:[{role:'user',content:p}],max_tokens:700,temperature:0,top_p:0.95})}).then(r=>r.json()).then(j=>{const m=j.choices[0].message;return {content:m.content||'',reasoning:m.reasoning_content||'',finish:j.choices[0].finish_reason};}); }
(async()=>{
  const res=[];
  for (const p of PROMPTS){ const r=await chat(p); res.push({prompt:p,...r}); console.log(`${TAG} len=${r.content.length} rlen=${r.reasoning.length} fin=${r.finish} :: ${r.content.slice(0,80).replace(/\n/g,' ')}`); }
  fs.writeFileSync(OUT, JSON.stringify(res,null,1));
})().catch(e=>{console.error(e);process.exit(1);});
