// Baked-model evaluation: one server on PORT, same classifier as every other run.
// Thin wrapper over eval_suite.js so the old command still works.
//
//   PORT=8083 node scripts/eval_baked.js
//   TAG=baked-s030 PORT=8083 REPS=3 MAX=700 node scripts/eval_suite.js
const path = require('path');
if (!process.env.TAG) process.env.TAG = 'baked';
if (!process.env.PORT) process.env.PORT = '8081';
require(path.join(__dirname, 'eval_suite.js'));
