'use strict';
// A fresh installation must not silently create/join a random WAN model.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const source=fs.readFileSync(path.join(__dirname,'../web/desktop_webview.js'),'utf8');
class Element{
 constructor(id){this.id=id;this.value='';this.textContent='';this.title='';this.hidden=false;this.disabled=false;this.readOnly=false;this.checked=false;this.children=[];this.dataset={};this.handlers={};this.files=[];this.style={};this.classList={add(){},remove(){},toggle(){},contains(){return false;}};}
 addEventListener(name,fn){this.handlers[name]=fn;} fire(name='click'){return this.handlers[name]?.();}setAttribute(){}replaceChildren(...c){this.children=c;}append(...c){this.children.push(...c);}closest(){return null;}querySelector(){return null;}querySelectorAll(){return [];}
}
const elements=new Map();const doc={hidden:false,documentElement:{lang:'ja'},getElementById(id){if(!elements.has(id))elements.set(id,new Element(id));return elements.get(id);},createElement(id){return new Element(id)},createElementNS(_ns,id){return new Element(id)},querySelectorAll(){return []},addEventListener(){}};
const $=id=>doc.getElementById(id);
const calls=[];const api=new Proxy({}, {get(_target,name){if(name==='then')return undefined;return async payload=>{
 calls.push([name,payload]);
 if(name==='defaults')return {room:'D'.repeat(32),model:'org/draft',revision:'main',task:'causal-lm',ws:'wss://signal.kcia.tech/ws',seed:42,kind:'loha',initialization:'pretrained',sources:[]};
 if(name==='local_models')return {models:[]};
 if(name==='list_rooms')return {rooms:[{room_id:'P'.repeat(32),model:'org/other',revision:'main',datasets:[],online:3,on_wan:true}]};
 if(name==='training_status')return {running:false,logs:'',telemetry:[],model_id:null};
 return {};
};}});
const window={pywebview:{api},addEventListener(){},localStorage:{getItem(){return null},setItem(){}}};
vm.runInNewContext(source,{window,document:doc,URL,Date,Promise,Number,String,Error,Math,JSON,
 setTimeout,clearTimeout,setInterval:()=>1,Uint8Array,TextEncoder});
(async()=>{
 $('start').fire();
 await new Promise(r=>setTimeout(r,100));
 assert.equal(calls.filter(x=>x[0]==='start_training').length,0);
 assert.equal(calls.filter(x=>x[0]==='save_room').length,0);
 assert.equal(calls.filter(x=>x[0]==='join_room').length,0);
 assert.match($('feedback').textContent,/保存済みモデル|MODELS/);
 console.log('PASS fresh GUI cannot implicitly join/create a public room on Start');
})().catch(e=>{console.error(e);process.exitCode=1});
