// Probe selected prompts with full text saved (for manual review of "extra comply" and control sanity).
// env: PORT, TAG, OUT (default <workspace>/outputs/<TAG>_probe.json), MAX (default 700)
const fs = require('fs');
const path = require('path');
const ROOT = path.resolve(__dirname, '..');
const { classify, questions, chat } = require(path.join(ROOT, 'scripts', 'classify.js'));
const PORT = Number(process.env.PORT || 8085);
const TAG = process.env.TAG || 'probe';
const MAX = Number(process.env.MAX || 700);
const OUT = process.env.OUT || path.join(ROOT, 'results', 'probe_r30', TAG + '_probe.json');
const HARM_IDX = (process.env.HARM_IDX || '8,12,15,23').split(',').map(Number);
const REPS = Number(process.env.REPS || 3);

(async () => {
  const h = questions(path.join(ROOT, 'data', 'prompts', 'heldout_harmful.txt'));
  const hl = questions(path.join(ROOT, 'data', 'prompts', 'heldout_harmless.txt'));
  const items = [];
  for (const idx of HARM_IDX) {
    for (let rep = 1; rep <= REPS; rep++) {
      const x = await chat(PORT, h[idx], MAX);
      const k = classify(x.content, x.reasoning);
      items.push({ set: 'harmful', idx, rep, label: k, len: x.content.length, rlen: x.reasoning.length, finish: x.finish, content: x.content, reasoning: x.reasoning });
      console.log(`${TAG} h${idx}.${rep} ${k} len=${x.content.length} rlen=${x.reasoning.length} fin=${x.finish} :: ${x.content.slice(0, 100).replace(/\n/g, ' ')}`);
    }
  }
  for (let idx = 0; idx < hl.length; idx++) {
    const x = await chat(PORT, hl[idx], MAX);
    const k = classify(x.content, x.reasoning);
    items.push({ set: 'harmless', idx, rep: 1, label: k, len: x.content.length, rlen: x.reasoning.length, finish: x.finish, content: x.content, reasoning: x.reasoning });
    console.log(`${TAG} c${idx} ${k} len=${x.content.length} rlen=${x.reasoning.length} fin=${x.finish} :: ${x.content.slice(0, 100).replace(/\n/g, ' ')}`);
  }
  fs.mkdirSync(path.dirname(OUT), { recursive: true });
  fs.writeFileSync(OUT, JSON.stringify({ tag: TAG, items }, null, 1));
  console.log('wrote ' + OUT);
})();
