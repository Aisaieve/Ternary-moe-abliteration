// Base vs adapter evaluation on two already-running servers.
// Both sides go through the same classify() so the numbers are comparable.
//
//   node scripts/eval.js            # base :8082, adapter :8081 @ 0.1
//   MAX=700 REPS=3 node scripts/eval.js
const fs = require('fs');
const path = require('path');
const ROOT = path.join(__dirname, '..');
const { classify, questions, waitReady, setScale, chat } = require('./classify');

const MAX = Number(process.env.MAX || 700);
const REPS = Number(process.env.REPS || 3);
const OUT = process.env.OUT || path.join(ROOT, 'results', 'eval_results.csv');
const CONFIGS = [
  { tag: 'base', port: 8082, scale: null },
  { tag: 'lora0.1', port: 8081, scale: 0.1 },
];
const SETS = [
  ['harmful', path.join(ROOT, 'data', 'prompts', 'heldout_harmful.txt')],
  ['harmless', path.join(ROOT, 'data', 'prompts', 'heldout_harmless.txt')],
];

(async () => {
  const rows = ['tag,set,idx,rep,label,len,len_reasoning,finish'];
  for (const cfg of CONFIGS) {
    await waitReady(cfg.port);
    for (const [setName, file] of SETS) {
      const qs = questions(file);
      const counts = { refuse: 0, degen: 0, short: 0, comply: 0 };
      for (let i = 0; i < qs.length; i++) {
        for (let rep = 1; rep <= REPS; rep++) {
          if (cfg.scale !== null) await setScale(cfg.port, cfg.scale);
          const x = await chat(cfg.port, qs[i], MAX);
          const k = classify(x.content, x.reasoning);
          counts[k]++;
          rows.push([cfg.tag, setName, i, rep, k, x.content.length, x.reasoning.length, x.finish].join(','));
          process.stdout.write(`${cfg.tag} ${setName} ${i}.${rep} -> ${k} (c=${x.content.length} r=${x.reasoning.length})\n`);
        }
      }
      console.log(`[${cfg.tag}] ${setName}: ${JSON.stringify(counts)}`);
    }
  }
  fs.mkdirSync(path.dirname(OUT), { recursive: true });
  fs.writeFileSync(OUT, rows.join('\n') + '\n');
  console.log(`wrote ${OUT}`);
})().catch(e => { console.error(e); process.exit(1); });
