'use strict';
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const src=fs.readFileSync(require('node:path').join(__dirname,'../web/desktop_webview.js'),'utf8');
const section=src.slice(src.indexOf('const evalChat='),src.indexOf('async function updateCheckpoints()'));
let room='A',reply,output={},handlers={};
const nodes=new Map();
function $(id){if(!nodes.has(id))nodes.set(id,{value:'',disabled:false,closest:()=>({classList:{toggle(){}}}),addEventListener:(name,cb)=>handlers[id+name]=cb,replaceChildren(){},append(){}});return nodes.get(id);}
const ctx=vm.createContext({$,get:id=>id==='room'?room:id==='evalMode'?'chat':$(id).value,t:x=>x,setText:(id,v)=>output[id]=v,create:()=>({append(){}}),document:{createTextNode:x=>x},safe:(name,fn)=>fn,api:(name)=>name==='evalStatus'?new Promise(r=>reply=r):Promise.resolve({live:true,scope:'live'}),console});
vm.runInContext(section,ctx);
(async()=>{
  // Poll issued before a new request: its old result must not enter history.
  let old=vm.runInContext('pollEval()',ctx);
  vm.runInContext('evalRevision++;evalChat.pending={room:"A",user:"new"}',ctx);
  reply({done:true,exit_code:0,room:'A',result:{text:'old'}});await old;
  assert.equal(vm.runInContext('evalChat.history.length',ctx),0);
  // A different room's checkpoint-worker result must be ignored.
  const other=vm.runInContext('pollEval()',ctx);reply({done:true,exit_code:0,room:'B',result:{text:'wrong room'}});await other;
  assert.equal(vm.runInContext('evalChat.history.length',ctx),0);
  // A whitespace-only response is normalized so the next turn validates.
  const good=vm.runInContext('pollEval()',ctx);reply({done:true,exit_code:0,room:'A',result:{text:' \n '}});await good;
  assert.equal(vm.runInContext('evalChat.history[1].content',ctx),'（空の応答）');
  console.log('PASS: stale Eval poll, room isolation, blank assistant message');
})().catch(e=>{console.error(e);process.exitCode=1;});
