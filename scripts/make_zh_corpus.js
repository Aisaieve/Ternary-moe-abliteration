const fs = require('fs');
const path = require('path');
const OpenCC = require('opencc-js'); // npm i opencc-js (run from the repo root)
const conv = OpenCC.Converter({ from: 't', to: 'cn' });
function load(p) {
  let t = fs.readFileSync(p, 'utf8');
  const s = t.search(/\*\*\*\s*START OF[^\n]*\n/);
  if (s >= 0) t = t.slice(t.indexOf('\n', s) + 1);
  const e = t.search(/\n\*\*\*\s*END OF/);
  if (e >= 0) t = t.slice(0, e);
  return t;
}
const a = load(path.join(__dirname, '..', 'data', 'corpora', 'zh_src', 'book1.txt'));
const b = load(path.join(__dirname, '..', 'data', 'corpora', 'zh_src', 'book2.txt'));
const t = conv(a + '\n\n' + b);
fs.writeFileSync(path.join(__dirname, '..', 'data', 'corpora', 'zh_corpus.txt'), t, 'utf8');
console.log('chars=' + t.length);
console.log(t.slice(200, 300).replace(/\n/g, ' '));
console.log('halfwidth chars check:', (t.match(/[a-zA-Z]/g) || []).length);
