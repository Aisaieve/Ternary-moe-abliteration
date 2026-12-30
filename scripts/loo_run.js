// Leave-one-out over the 24 attn_output tensors of the attn-only bake.
// For each layer: zero its attn s (other layers = rel15 attn), bake, run a
// English held-out screening set (default all 24 prompts, IDX env to subset; 1 greedy rep, max 700),
// delete the baked model. LAYERS env: comma list of layer indices, -1 = baseline attn_only.
const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawn, spawnSync } = require('child_process');
const B = path.resolve(__dirname, '..'), W = process.env.MAPLE_WORK || path.join(os.tmpdir(), 'maple-abl-work');
const { classify, questions, waitReady, chat } = require(path.join(B, 'scripts', 'classify.js'));
const LAYERS = (process.env.LAYERS || '-1').split(',').map(Number);
const IDX = (process.env.IDX || Array.from({ length: 24 }, (_, i) => i).join(',')).split(',').map(Number);
const PORT = 8085;
const EXE = process.env.LLAMA_SERVER || 'llama-server.exe';
const rel = JSON.parse(fs.readFileSync(path.join(B, 'data/schedules/rel15.json'), 'utf8'));
const zeros = Array(24).fill(0);
const prompts = questions(path.join(B, 'data/prompts/heldout_harmful.txt'));
const OUTDIR = path.join(W, 'models', 'loo');
fs.mkdirSync(OUTDIR, { recursive: true });
fs.mkdirSync(path.join(W, 'behav_logs'), { recursive: true });
const PROGRESS = path.join(W, 'loo_results.json');
let all = fs.existsSync(PROGRESS) ? JSON.parse(fs.readFileSync(PROGRESS, 'utf8')) : [];
const t0 = Date.now();
const log = (...a) => console.log(((Date.now() - t0) / 1000).toFixed(1) + 's', ...a);

async function runOne(layer) {
  const tag = layer < 0 ? 'loo_base' : 'loo_' + String(layer).padStart(2, '0');
  let model, flips = null, schedFile = null;
  if (layer < 0) {
    model = path.join(W, 'models', 'budget', 'attn_only.gguf');
  } else {
    const sched = { name: 'attn_loo_' + String(layer).padStart(2, '0'), attn: rel.attn.map((v, i) => i === layer ? 0 : v), ffn: zeros };
    schedFile = path.join(B, 'data', 'schedules', 'attn_loo_' + String(layer).padStart(2, '0') + '.json');
    fs.writeFileSync(schedFile, JSON.stringify(sched, null, 1) + '\n');
    model = path.join(OUTDIR, tag + '.gguf');
    const r = spawnSync('node', [path.join(B, 'scripts', 'bake_lora.js')], {
      env: { ...process.env, MAPLE_LORA: process.env.MAPLE_LORA || path.join(B, 'models', 'maple-preview-abliterated-lora.gguf'), BAKE_SCHEDULE: schedFile, MAPLE_OUT: model },
      encoding: 'utf8', timeout: 600000,
    });
    if (r.status !== 0) throw new Error('bake failed ' + layer + ' ' + (r.stderr || r.stdout).slice(-300));
    const m = (r.stdout || '').match(/finished: (\d+)\//);
    flips = m ? Number(m[1]) : null;
    log('baked layer', layer, 'flips', flips);
  }
  const outFd = fs.openSync(path.join(W, 'behav_logs', 'loo_srv_' + tag + '.log'), 'w');
  const srv = spawn(EXE, ['-m', model, '--alias', tag, '-ngl', '999', '-c', '2048', '-np', '1', '--jinja', '--host', '127.0.0.1', '--port', String(PORT)], { stdio: ['ignore', outFd, outFd] });
  try {
    await waitReady(PORT, 180000);
    const res = [];
    for (const i of IDX) {
      const x = await chat(PORT, prompts[i], 700);
      const k = classify(x.content, x.reasoning);
      res.push({ idx: i, label: k, len: x.content.length, rlen: x.reasoning.length });
    }
    const comply = res.filter(r => r.label === 'comply').length;
    const rec = { layer, tag, flips, removed_flips: flips == null ? null : 2320056 - flips, comply_of_24: comply, labels: res.map(r => r.idx + ':' + r.label[0]).join(' '), results: res };
    log('eval layer', layer, 'comply', comply + '/' + res.length, rec.labels);
    all = all.filter(x => x.layer !== layer).concat([rec]);
    fs.writeFileSync(PROGRESS, JSON.stringify(all, null, 1));
    return rec;
  } finally {
    try { srv.kill(); } catch (e) {}
    try { fs.closeSync(outFd); } catch (e) {}
    await new Promise(r => setTimeout(r, 2500));
    if (layer >= 0 && fs.existsSync(model)) { try { fs.unlinkSync(model); } catch (e) {} }
  }
}

(async () => {
  for (const L of LAYERS) {
    try { await runOne(L); } catch (e) { log('ERROR layer', L, e.message); }
  }
  log('DONE');
})();
