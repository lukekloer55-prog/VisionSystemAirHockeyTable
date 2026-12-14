const fs = require('fs');
const vm = require('vm');
const assert = require('assert/strict');
const root = __dirname;
for (const file of fs.readdirSync(root).filter(x => x.endsWith('.html'))) {
  const html = fs.readFileSync(root+'/'+file, 'utf8');
  for (const match of html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)) new vm.Script(match[1], {filename:file});
}
const timers = new Map(); let next = 0, calls = 0, release;
const context = vm.createContext({Response,AbortController,Map,Error,fetch:async()=>{calls++;await new Promise(r=>release=r);return new Response('{"ok":true}')},setTimeout:fn=>{const id=++next;timers.set(id,fn);return id},clearTimeout:id=>timers.delete(id)});
vm.runInContext(fs.readFileSync(root+'/panel_requests.js','utf8'), context);
(async()=>{
 const a=vm.runInContext("panelFetch('/api/state')",context), b=vm.runInContext("panelFetch('/api/state')",context);
 assert.equal(calls,1);release();const [one,two]=await Promise.all([a,b]);assert.notEqual(one,two);assert.deepEqual(await one.json(),{ok:true});assert.deepEqual(await two.json(),{ok:true});assert.equal(timers.size,0);
 context.fetch=async(url,{signal})=>({status:200,headers:{},statusText:'OK',text:()=>new Promise((resolve,reject)=>signal.addEventListener('abort',()=>reject(Object.assign(new Error('abort'),{name:'AbortError'}))))});
 const hanging=vm.runInContext("panelFetch('/api/slow')",context);await new Promise(setImmediate);Array.from(timers.values()).forEach(f=>f());await assert.rejects(hanging,/did not respond in time/);assert.equal(timers.size,0);
 context.fetch=async()=>new Response('{"recovered":true}');const retry=await vm.runInContext("panelFetch('/api/slow')",context);assert.deepEqual(await retry.json(),{recovered:true});
 console.log('PASS all inline JavaScript syntax, concurrent polling deduplication, independent response readers, body-read timeout, timer cleanup and retry after timeout');
})().catch(e=>{console.error(e);process.exitCode=1});
