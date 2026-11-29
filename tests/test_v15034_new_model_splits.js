"use strict";
// Test the Hub split choice without loading a WebView or making Hub requests.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const source=fs.readFileSync(path.join(__dirname,'../web/desktop_webview.js'),'utf8');
const begin=source.indexOf('function recommendedPtVariant(variants)');
const end=source.indexOf('let newPtEditing=',begin);
assert.ok(begin>0&&end>begin);
const selected=vm.runInNewContext(source.slice(begin,end)+'\nrecommendedPtVariant',{});
const splitSet=Array.from({length:10},(_,i)=>({config:'default',split:'train_'+String(i+1).padStart(2,'0')}));
assert.equal(selected(splitSet).split,'train_01');
assert.equal(selected([{config:'default',split:'train'},{config:'default',split:'test'}]).split,'train');
assert.equal(selected([{config:'a',split:'train'},{config:'b',split:'train'}]),null);
assert.equal(selected([]),null);
assert.ok(source.indexOf("api('preflightTrain'")<source.indexOf("api('switch'",source.indexOf('async function startOrResume()')));
assert.ok(source.includes("api('preflightDatasets',{sources:data.sources})"));
console.log('PASS: 10-shard Qwen dataset split selection, no guessed multi-config, prelaunch validation');
