'use strict';
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
const root=path.join(__dirname,'..');
const html=fs.readFileSync(path.join(root,'web/desktop_webview.html'),'utf8');
const js=fs.readFileSync(path.join(root,'web/desktop_webview.js'),'utf8');
for(const id of ['modelCumulativePeers','modelCumulativeTraining','modelPeerCount']){
 assert.match(html,new RegExp('id="'+id+'"'));
 assert.match(js,new RegExp("setText\\('"+id+"'"));
}
assert.match(html,/累計参加ピア数/);
assert.match(html,/累計訓練時間/);
assert.match(js,/cumulative_participants:prev\?\.cumulative_participants\?\?x\.cumulative_participants/);
assert.match(js,/training_seconds:prev\?\.training_seconds\?\?x\.training_seconds/);
// Exercise number formatting on server-provided nonnegative cumulative data.
const start=js.indexOf('const roomMetric=');
const end=js.indexOf('function statusClass',start);
assert(start!==-1&&end>start);
const context=vm.createContext({Math,Number,String,models:[],get:()=>''});
vm.runInContext(js.slice(start,end),context);
assert.equal(vm.runInContext('formatTrainingHours(3600)',context),'1.0h');
assert.equal(vm.runInContext('formatTrainingHours(3600*150)',context),'150h');
assert.equal(vm.runInContext('formatTrainingHours(120)',context),'2min');
console.log('PASS selected-model metrics, restored server counters and hour formatting');
