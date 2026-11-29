// Run with node; isolate the RPC gate without starting a WebView.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const path=require('node:path');
const source=fs.readFileSync(path.join(__dirname,'../web/desktop_webview.js'),'utf8');
const context=vm.createContext({});
vm.runInContext(source.slice(source.indexOf('const pollingRoutes='),source.indexOf('async function api(action')),context);
(async()=>{
 let calls=0,resolve;
 const bridge={history:()=>{calls++;return new Promise(r=>{resolve=r;});}};
 const call=room=>context.invokeRPC(bridge,'history','history',{room});
 const a=call('A'),b=call('A');
 assert.equal(a,b);
 await assert.rejects(call('B'),/RPC busy/);
 assert.equal(calls,1);
 resolve(42);assert.equal(await a,42);
 const c=call('B');await Promise.resolve();assert.equal(calls,2);resolve(43);assert.equal(await c,43);
})().catch(e=>{console.error(e);process.exitCode=1;});
