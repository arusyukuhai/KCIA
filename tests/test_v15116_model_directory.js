'use strict';
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const source=fs.readFileSync(path.join(__dirname,'../web/desktop_webview.js'),'utf8');
const html=fs.readFileSync(path.join(__dirname,'../web/desktop_webview.html'),'utf8');
assert.match(html,/<select id="modelActivity"><option value="active" selected/);
assert.match(source,/refreshModels\(\{automatic:true\}\)\.catch\(\(\)=>\{\}\);\},15000\)/);
let vals={ws:'wss://one.test/ws',modelScope:'public',networkMode:'internet',modelFilter:'',modelSort:'popular',modelActivity:'active'};
const ids=['a','b','c','d','e'].map(c=>c.repeat(32)), [A,B,C,D,E]=ids;
const make=(room_id,online,extra={})=>({room_id,model:room_id[0],revision:'main',datasets:[],online,...extra});
const mem=new Map(); const elements=new Map();
const $=id=>{if(!elements.has(id))elements.set(id,{addEventListener(){},setAttribute(){},textContent:'',disabled:false});return elements.get(id);};
let publicReads=0,localReads=0,fail=false,remote=[make(A,4),make(B,0),make(C,0)],local=[make(C,0,{local:true,wan_registered:true})],pending=null;
const context=vm.createContext({models:[],selected:null,selectedByUser:false,run:{},startupPreferredRoom:null,activatedRoom:null,modelPage:0,lang:'ja',get:id=>vals[id]||'',window:{localStorage:{getItem:key=>mem.get(key),setItem:(k,v)=>mem.set(k,v)}},$,m:x=>Number(x)||0,console:{warn(){}},Date,Map,Set,Math,Number,String,JSON,Promise,Error,modelKey:x=>x.room_id,compatibilityKey:x=>x.model,cachedCompatibility:()=>null,queueCompatibility(){},drawModels(){},drawSelection(){},safe:(_t,f)=>f,
 api:(action)=>{if(action==='publicModels'){publicReads++;if(pending)return pending;if(fail)return Promise.reject(Error('offline'));return Promise.resolve({rooms:remote});}localReads++;return Promise.resolve({models:local});}});
const part=(a,b)=>source.slice(source.indexOf(a),source.indexOf(b,source.indexOf(a)));
vm.runInContext(part('const roomMetric=','function formatTrainingHours')+part('let directoryWs=null,','// Persist only the local UI preference.'),context);
const evaluate=s=>vm.runInContext(s,context), list=()=>Array.from(evaluate('modelFiltered().map(x=>x.room_id)'));
async function refresh(options=''){await evaluate(`refreshModels(${options})`);await evaluate('directoryRemoteTask');}
(async()=>{
 await refresh();assert.deepEqual(list(),[A,C]);assert.equal(context.selected.room_id,A);
 vals.modelActivity='all';assert.deepEqual(new Set(list()),new Set([A,B,C]));
 vals.modelActivity='active';evaluate(`favoriteRooms().add('${B}')`);assert.deepEqual(new Set(list()),new Set([A,B,C]));
 vals.modelActivity='favorites';assert.deepEqual(list(),[B]);vals.modelActivity='active';
 context.selected=context.models.find(x=>x.room_id===A);context.selectedByUser=true;
 const before=localReads;remote=[make(A,0),make(B,2),make(C,0),make(D,10)];await refresh('{automatic:true}');assert.equal(localReads,before);assert.equal(context.selected.room_id,A);assert.ok(list().includes(A));assert.equal(list()[0],D);
 fail=true;const saved=list();await refresh('{automatic:true}');assert.deepEqual(list(),saved);assert.equal(evaluate('directoryStale'),true);assert.equal(evaluate(`modelOnlineText(models.find(x=>x.room_id==='${D}'))`),'~10');
 fail=false;remote=[make(A,1),make(E,3)];await refresh('{automatic:true}');assert.equal(evaluate('directoryStale'),false);assert.ok(!list().includes(D));assert.equal(context.selected.room_id,A);
 let resolve;pending=new Promise(r=>resolve=r);const reads=publicReads;await Promise.all([refresh('{automatic:true}').catch(()=>{}),Promise.resolve().then(()=>evaluate('refreshModels({automatic:true})')),Promise.resolve().then(()=>{assert.equal(publicReads,reads+1);resolve({rooms:[make(A,1)]});pending=null;})]);assert.equal(publicReads,reads+1);
 // Switching servers cannot leak cached rooms or favorite IDs from the previous server.
 vals.ws='wss://two.test/ws';remote=[make(E,0)];local=[];await refresh();assert.deepEqual(list(),[]);assert.equal(evaluate('favoriteRooms().size'),0);assert.equal(context.selected,null);
 console.log('PASS model directory: offline filter, saved/favorite exceptions, stable selection, 15s refresh, local scan throttling, error cache, request coalescing, server isolation');
})().catch(e=>{console.error(e);process.exitCode=1;});
