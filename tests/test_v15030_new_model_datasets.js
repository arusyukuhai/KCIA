'use strict';
// Browser-independent regression for the shared NEW MODEL / DATASETS draft.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const html=fs.readFileSync(path.join(__dirname,'../web/desktop_webview.html'),'utf8');
for(const id of ['newPtEditor','newPtSources','newPtRepo','newPtRevision','newPtConfig','newPtSplit','newPtWeight','newPtColumns','newPtApply','newPtPin','newPtInspect','newPtBrowse','newSftOn','newPpoOn','newSftBrowse','newPpoBrowse','newDraftChecklist'])
  assert.ok(html.includes(`id="${id}"`),`missing ${id}`);
class Element {
 constructor(id){this.id=id;this.value='';this.textContent='';this.title='';this.hidden=false;this.open=false;this.disabled=false;this.readOnly=false;this.checked=false;this.children=[];this.dataset={};this.handlers={};this.files=[];this.style={};this.classList={add(){},remove(){},toggle(){},contains(){return false;}};}
 addEventListener(name,fn){this.handlers[name]=fn;}
 fire(name='click'){return this.handlers[name]?.();}
 setAttribute(){}replaceChildren(...children){this.children=children;}append(...children){this.children.push(...children);}
 closest(){return null;}querySelectorAll(){return [];}querySelector(){return null;}focus(){}
}
const nodes=new Map(),doc={hidden:false,documentElement:{lang:'ja'},
 getElementById(id){if(!nodes.has(id))nodes.set(id,new Element(id));return nodes.get(id);},
 createElement(id){return new Element(id);},createElementNS(_ns,id){return new Element(id);},querySelectorAll(){return []},addEventListener(){}};
const $=id=>doc.getElementById(id);
const ctx=vm.createContext({document:doc,window:{pywebview:{api:{}},addEventListener(){},localStorage:{getItem(){return null;},setItem(){}}},URL,Date,Promise,Number,String,Error,Math,JSON,Object,setTimeout:()=>1,clearTimeout(){},setInterval:()=>1,Uint8Array,TextEncoder,requestAnimationFrame:cb=>cb()});
vm.runInContext(fs.readFileSync(path.join(__dirname,'../web/desktop_webview.js'),'utf8'),ctx);
const run=s=>vm.runInContext(s,ctx);
const v=(repo,weight=1,columns={text:'text'})=>({repo,revision:'main',config:null,split:'train',weight,columns});
run('applyMixed({enabled:false})');
assert.equal(run('sources.length'),0);
run(`appendDataset(${JSON.stringify(v('abc/corpus'))})`);
assert.equal(run('sources.length'),1);
assert.equal($('newPtSources').children.length,1);
assert.ok($('newPtCount').textContent.includes('1 / 12'));
assert.throws(()=>run(`appendDataset(${JSON.stringify(v('abc/corpus'))})`),/既に追加|already/);
assert.throws(()=>run(`appendDataset(${JSON.stringify(v('abc/bad',1,{text:'text',target:'hack'}))})`),/列/);
assert.throws(()=>run(`appendDataset(${JSON.stringify(v('abc/bad',101))})`),/ウェイト/);
assert.throws(()=>run(`appendDataset(${JSON.stringify(v('abc/bad',1,{}))})`),/列/);
run(`appendDataset(${JSON.stringify(v('abc/second',2,{input:'prompt',target:'response'}))})`);
assert.equal(run('sources.length'),2);
run(`appendDataset(${JSON.stringify(v('abc/corpus',3,{text:'body'}))},0)`);
assert.equal(run('sources.length'),2);
assert.equal(run('sources[0].columns.text'),'body');
assert.equal(run('sources[0].weight'),3);
run('fillNewPtEditor(sources[1],1)');
assert.equal($('newPtRepo').value,'abc/second');
assert.equal($('newPtColumns').value,'input=prompt,target=response');
assert.equal($('newPtEditor').open,true);
assert.equal(run('parseDatasetColumns("text=text").text'),'text');
assert.equal(run('parseDatasetColumns("input=x,target=y").target'),'y');
assert.throws(()=>run('parseDatasetColumns("text=text,unknown=oops")'),/列/);
assert.throws(()=>run('parseDatasetColumns("text=text,text=foo")'),/列/);
$('model').value='abc/model';$('newSftOn').checked=true;$('newSftOn').fire('change');
assert.equal($('mixSftEnabled').value,'on');assert.equal($('mixEnabled').value,'on');
assert.ok($('newDraftChecklist').textContent.includes('SFT'));
$('newSftOn').checked=false;$('newSftOn').fire('change');
assert.equal($('mixSftEnabled').value,'off');assert.equal($('mixEnabled').value,'off');
console.log('PASS: NEW MODEL direct PT add/edit/duplicate/schema validation and SFT quick toggle');
