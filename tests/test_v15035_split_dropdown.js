'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
const html=fs.readFileSync(path.join(__dirname,'../web/desktop_webview.html'),'utf8');
for(const id of ['newPtSplit','split','mixSftHfSplitChoice','mixPpoHfSplitChoice']){
 assert.match(html,new RegExp('<select id="'+id+'"'));
}
const js=fs.readFileSync(path.join(__dirname,'../web/desktop_webview.js'),'utf8');
const begin=js.indexOf('const ALL_HF_SPLITS='),end=js.indexOf('let newPtEditing=',begin);
assert.ok(begin>0&&end>begin);
const elements=new Map();
function getElement(id){if(!elements.has(id))elements.set(id,{value:'',children:[],replaceChildren(...nodes){this.children=nodes;}});return elements.get(id)}
const ctx={create:()=>({value:'',textContent:''}),$:getElement,get:id=>getElement(id).value};
vm.runInNewContext(js.slice(begin,end)+`;
this.helpers={updateSplitChoices,updateNewPtSplitForConfig,updateDatasetSplitForConfig,updateMixedSplitOptions};
this.setNew=v=>newPtVariants=v;
this.setDataset=v=>datasetVariants=v;
this.setMixed=(t,v)=>mixedSplitVariants[t]=v;`,ctx);
const {updateSplitChoices,updateNewPtSplitForConfig,updateDatasetSplitForConfig,updateMixedSplitOptions}=ctx.helpers;
const shards=Array.from({length:10},(_,i)=>({config:'default',split:'train_'+String(i+1).padStart(2,'0')}));
ctx.setNew(shards);getElement('newPtConfig').value='default';getElement('newPtSplit').value='train';updateNewPtSplitForConfig();
assert.equal(getElement('newPtSplit').children.length,11);
assert.equal(getElement('newPtSplit').value,'__all__');
getElement('newPtSplit').value='train_07';updateNewPtSplitForConfig();
assert.equal(getElement('newPtSplit').value,'train_07');
ctx.setDataset([...shards,{config:'secondary',split:'validation'}]);
getElement('config').value='secondary';getElement('split').value='train';updateDatasetSplitForConfig();
assert.deepEqual(getElement('split').children.map(o=>o.value),['__all__','validation']);
getElement('mixSftHfConfig').value='default';getElement('mixSftHfSplit').value='train_09';
ctx.setMixed('Sft',shards);updateMixedSplitOptions('Sft');
assert.equal(getElement('mixSftHfSplitChoice').value,'train_09');
getElement('mixPpoHfConfig').value='secondary';getElement('mixPpoHfSplit').value='train';
ctx.setMixed('Ppo',[{config:'secondary',split:'train_10'}]);updateMixedSplitOptions('Ppo');
assert.equal(getElement('mixPpoHfSplitChoice').value,'__all__');
updateSplitChoices('newPtSplit',[],'custom-test');
assert.equal(getElement('newPtSplit').value,'custom-test');
console.log('PASS: PT/DATASETS/SFT/PPO split dropdowns and config-aware filtering');
