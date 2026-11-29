'use strict';
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const source=fs.readFileSync(path.join(__dirname,'../web/desktop_webview.js'),'utf8');
const ROOM_A='A'.repeat(32),ROOM_B='B'.repeat(32),ROOM_C='C'.repeat(32);
const sources=[{repo:'org/dataset',revision:'main',config:null,split:'train',columns:{text:'text'},weight:1}];
const manifest={version:2,model:{id:'org/trained',revision:'main',architecture:'causal-lm'},
  datasets:{seed:42,sources},adapter:{kind:'loha',target_scope:'architecture'},code:{source:'',sha256:''}};
const training={room_id:ROOM_A,model:'org/trained',revision:'main',datasets:['org/dataset'],task:'causal-lm',local:true,wan_registered:false,online:0};
const browse={room_id:ROOM_B,model:'org/browsed',revision:'main',datasets:['org/dataset'],task:'causal-lm',local:true,wan_registered:true,online:0};
const remote={room_id:ROOM_C,model:'org/public',revision:'main',datasets:['org/dataset'],task:'causal-lm',on_wan:true,online:15};
function delay(ms){return new Promise(r=>setTimeout(r,ms));}
class Element {
  constructor(id){this.id=id;this.value='';this.textContent='';this.title='';this.hidden=false;this.disabled=false;
    this.readOnly=false;this.checked=false;this.children=[];this.dataset={};this.handlers={};this.files=[];this.style={};
    this.classList={add(){},remove(){},toggle(){},contains(){return false;}};}
  addEventListener(name,fn){this.handlers[name]=fn;}
  fire(name='click'){return this.handlers[name]?.();}
  setAttribute(){}
  replaceChildren(...children){this.children=children;}
  append(...children){this.children.push(...children);}
  closest(){return null;}
  querySelectorAll(){return [];}
  querySelector(){return null;}
}
const nodes=new Map();
const doc={hidden:false,documentElement:{lang:'ja'},
  getElementById(id){if(!nodes.has(id))nodes.set(id,new Element(id));return nodes.get(id);},
  createElement(x){return new Element(x)},createElementNS(_ns,x){return new Element(x)},
  querySelectorAll(){return [];},addEventListener(){}};
const $=id=>doc.getElementById(id);
let startCalls=[], selectCalls=[],localReads=0;
const defaults={room:'D'.repeat(32),model:'org/new',revision:'main',task:'causal-lm',ws:'wss://signal.kcia.tech/ws',
  last_room:ROOM_B,last_training_room:ROOM_A,seed:42,kind:'loha',rank:16,initialization:'pretrained',
  reinit_every:20,lr:0.0001,disk_cache_fraction:0.6,wide_lora_rank:4,push_fanout:2,max_journal_gb:4,
  local_steps:32,resource_cpu_threads:4,resource_gpu_fraction:0.8,sources};
const mock={
  defaults:async()=>{await delay(25);return defaults;},
  local_models:async()=>{localReads++;await delay(35);return {models:[training,browse]};},
  list_rooms:async()=>{await delay(140);return {rooms:[remote,browse]};},
  select_model:async({room})=>{selectCalls.push(room);await delay(30);return {manifest,sha256:'0'.repeat(64),local:true};},
  mixed_settings:async()=>({enabled:false}),peer_pt_settings:async()=>({}),
  model_compatibility:async()=>({status:'candidate',reason:'test'}),
  training_status:async()=>({running:false,telemetry:[],logs:'',model_id:null}),
  recommend_training:async()=>({rank:16,kind:'loha',wide_lora_rank:4,can_train:true,max_length:64,local_steps:32}),
  start_training:async o=>{startCalls.push(o);return {pid:9999};},
};
const windowEvents={};
const window={pywebview:{api:mock},addEventListener(name,fn){windowEvents[name]=fn;},localStorage:{getItem(){return null},setItem(){}}};
const context=vm.createContext({window,document:doc,URL,Date,Promise,Number,String,Error,Math,JSON,
  setTimeout,clearTimeout,setInterval:()=>1,Uint8Array,TextEncoder});
vm.runInContext(source,context);
(async()=>{
  // Start is clicked *before* defaults, local room discovery or restore finish.
  windowEvents.pywebviewready(); // WebView begins restoration on launch
  $('start').fire();           // Click before restoration has completed
  await delay(250);
  assert.equal(localReads>=2,true,'boot and Start must check local manifests');
  assert.deepEqual(selectCalls,[ROOM_A,ROOM_A],'actual last trained room wins over last browsed and popular WAN model');
  assert.equal(startCalls.length,1,'Start must launch after boot restore');
  assert.equal(startCalls[0].room,ROOM_A);
  assert.equal($('room').value,ROOM_A);
  assert.equal($('selectedModelId').textContent,'org/trained');
  assert.equal($('modelScope').value,'all','local-only training room must be visible in WAN mode');
  assert.ok(!String($('feedback').textContent).includes('MODELSで既存モデルを選択'));
  console.log('PASS auto restore last trained room, wait for boot, resist WAN directory race');
})().catch(e=>{console.error(e);process.exitCode=1});
