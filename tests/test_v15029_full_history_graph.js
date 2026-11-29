'use strict';
// Model switching must stop the OLD worker only after explicit Start and draw
// the NEW room's graph without merging the old worker's telemetry.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const source=fs.readFileSync(path.join(__dirname,'../web/desktop_webview.js'),'utf8');
const A='A'.repeat(32),B='B'.repeat(32),D='D'.repeat(32);
const sources=[{repo:'org/dataset',revision:'main',config:null,split:'train',columns:{text:'text'},weight:1}];
const rooms=[{room_id:A,model:'org/old',revision:'main',datasets:['org/dataset'],task:'causal-lm',local:true,online:1},
 {room_id:B,model:'org/new',revision:'main',datasets:['org/dataset'],task:'causal-lm',local:true,online:0}];
class Element{
 constructor(id){this.id=id;this.value='';this.textContent='';this.title='';this.hidden=false;this.disabled=false;this.readOnly=false;this.checked=false;this.children=[];this.dataset={};this.handlers={};this.files=[];this.style={};this.classList={add(){},remove(){},toggle(){},contains(){return false;}};}
 addEventListener(name,fn){this.handlers[name]=fn;}fire(name='click'){return this.handlers[name]?.();}setAttribute(){}replaceChildren(...c){this.children=c;}append(...c){this.children.push(...c);}closest(){return null;}querySelectorAll(){return [];}querySelector(){return null;}
}
const nodes=new Map();const doc={hidden:false,documentElement:{lang:'ja'},getElementById(id){if(!nodes.has(id))nodes.set(id,new Element(id));return nodes.get(id);},createElement(id){return new Element(id);},createElementNS(_ns,id){return new Element(id);},querySelectorAll(){return [];},addEventListener(){}};
const $=id=>doc.getElementById(id);
let current=A,stopped=0,switched=0,historyCalls=[],startCalls=[];
const oldTelemetry=[{steps:100,loss:9.9,elapsed_s:100,emitted:3,inbound_applied:2}],newTelemetry=[{steps:4,loss:1.2,elapsed_s:4,emitted:1,inbound_applied:0}];
const mock={
 defaults:async()=>({room:D,model:'org/draft',revision:'main',task:'causal-lm',ws:'wss://signal.kcia.tech/ws',last_room:A,last_training_room:A,seed:42,kind:'loha',rank:16,initialization:'pretrained',reinit_every:20,lr:0.0001,disk_cache_fraction:.6,wide_lora_rank:4,push_fanout:2,max_journal_gb:4,local_steps:32,resource_cpu_threads:4,resource_gpu_fraction:.8,sources}),
 local_models:async()=>({models:rooms}),list_rooms:async()=>({rooms:[]}),
 select_model:async({room})=>({manifest:{version:2,model:{id:room===A?'org/old':'org/new',revision:'main',architecture:'causal-lm'},datasets:{seed:42,sources},adapter:{kind:'loha',target_scope:'architecture'},code:{source:'',sha256:''}},sha256:'f'.repeat(64),local:true}),
 mixed_settings:async()=>({enabled:false}),peer_pt_settings:async()=>({}),model_compatibility:async()=>({status:'candidate',reason:'ok'}),
 recommend_training:async()=>({rank:16,kind:'loha',wide_lora_rank:4,can_train:true,max_length:64,local_steps:32}),
 training_status:async()=>({running:true,model_id:current,pid:88,telemetry:current===A?oldTelemetry:newTelemetry,logs:''}),
 training_history:async({room})=>{historyCalls.push(room);return {model_id:room,telemetry:room===A?oldTelemetry:newTelemetry};},
 switch_training:async({room,expected_active_room})=>{assert.equal(current,A);assert.equal(expected_active_room,A);assert.equal(room,B);stopped++;current=B;switched++;return {pid:999};},
 start_training:async o=>{startCalls.push(o);return {pid:123};},
};
const window={pywebview:{api:mock},addEventListener(){},localStorage:{getItem(){return null;},setItem(){}}};
const ctx=vm.createContext({window,document:doc,URL,Date,Promise,Number,String,Error,Math,JSON,setTimeout,clearTimeout,setInterval:()=>1,Uint8Array,TextEncoder,requestAnimationFrame:cb=>cb()});
vm.runInContext(source,ctx);
(async()=>{
 await vm.runInContext('boot()',ctx);
 await vm.runInContext('poll()',ctx);
 assert.equal(current,A);
 // Merely clicking the different model card must retarget the graph, but
 // never disconnect a healthy peer or implicitly start another trainer.
 const index=vm.runInContext(`modelFiltered().findIndex(x=>x.room_id==='${B}')`,ctx);
 assert.ok(index>=0);
 $('modelCards').children[index].fire('click');
 assert.equal(current,A,'browsing alone must NOT stop the old worker');
 assert.equal(stopped,0);
 await vm.runInContext('refreshChartHistory(true)',ctx);
 const before=vm.runInContext('chartPoints("loss")',ctx);
 assert.ok(before.length>0,'new model historical graph should be visible even while old worker runs');
 assert.ok(before.every(p=>p.y===1.2),'old model loss must NEVER be blended into selected graph');
 assert.equal(vm.runInContext('graphRoom()',ctx),B);
 assert.equal($('room').value,A,'room configuration is not mutated until Start explicitly activates the card');
 await vm.runInContext('startOrResume()',ctx);
 assert.equal($('room').value,B);
 assert.equal(switched,1,'explicit Start must switch workers');
 assert.equal(stopped,1);
 assert.equal(startCalls.length,0,'do not use regular start RPC when old model is active');
 assert.equal(current,B);
 assert.equal(vm.runInContext('run.model_id',ctx),B);
 assert.ok(historyCalls.includes(B),'new graph must request new room history');
 const after=vm.runInContext('chartPoints("loss")',ctx);
 assert.ok(after.every(p=>p.y===1.2),'graphs must remain room-isolated after handoff');
 // Multiple peer profiles use a wall-time axis and MUST NOT overlay live
 // profile-local steps (which would overwrite unrelated older measurements).
 vm.runInContext('chartTelemetry=[{steps:0,elapsed_s:0,loss:1.2},{steps:3600,elapsed_s:3600,loss:1.2}];chartHistoryAxis="elapsed";latestTelemetry=[{steps:4,elapsed_s:4,loss:9.9}];',ctx);
 const lifetime=vm.runInContext('chartPoints("loss")',ctx);
 assert.equal(lifetime.length,2,'live peer step 4 must not be grafted into a combined wall-time history');
 assert.equal(lifetime[0].x,0);
 assert.equal(lifetime[1].x,3600);
 assert.ok(lifetime.every(p=>p.y===1.2));
 console.log('PASS: multi-profile full-range graph excludes unrelated live steps');
})().catch(e=>{console.error(e);process.exitCode=1});
