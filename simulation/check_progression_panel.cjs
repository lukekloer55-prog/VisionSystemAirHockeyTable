/* UI regressions: the last gate remains distinct from ongoing work and rehearsal. */
const fs=require('fs'),vm=require('vm'),assert=require('assert/strict');
const html=fs.readFileSync(__dirname+'/progression_panel.html','utf8');
const scripts=[...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)].map(x=>x[1]).filter(Boolean);
class Element {
 constructor(){this.textContent='';this.children=[];this.value='';this.hidden=false;this.className='';}
 append(child){this.children.push(child);}
 replaceChildren(...children){this.children=children;}
 set innerHTML(value){throw Error('Untrusted status must not be inserted as HTML');}
}
const elements=Object.fromEntries([...html.matchAll(/id="([^"]+)"/g)].map(x=>[x[1],new Element()]));
const stages=['Nearby','Wider','Stationary approach','Moving approach','Slow defense','Varied defense'].map(title=>({title,success_required:.8}));
const run={name:'saved',config:{adaptive_speed:true,confirmations:3,plateau_blocks:12,eval_episodes:32,block_steps:262144,continuous:true},status:{},running:true,checkpoint:true};
let payload={runs:[run],stages,errors:[]};
const document={getElementById:id=>elements[id],createElement:()=>new Element(),activeElement:null};
const context=vm.createContext({document,Option:function(text,value){this.text=text;this.value=value;},panelFetch:async()=>({ok:true,json:async()=>payload}),setInterval:()=>{},setTimeout,console});
// Drive refresh explicitly so each fixture has one complete request/DOM update.
vm.runInContext(scripts.join('\n').replace('refresh();setInterval(refresh,3000);',''),context);
elements.saved.value='saved';
async function refresh(status){run.status=status;elements.message.textContent='';await vm.runInContext('refresh()',context);assert.equal(elements.message.textContent,'');}
function text(id){return elements[id].textContent;}
(async()=>{
 await refresh({});
 assert.match(text('gate-context'),/No completed gate/);assert.equal(elements['gate-details'].hidden,true);
 assert.match(text('speed'),/not yet reported/);assert.doesNotMatch(text('speed'),/stages complete/);
 await refresh({stage:0,phase:'training',last:{stage:0,success_rate:.3,failure_rate:0}});
 assert.match(text('gate-context'),/older status/);assert.match(text('gate-message'),/updated trainer/);
 assert.match(text('metric-context'),/Stage 1: Nearby/);assert.equal(elements['gate-details'].hidden,true);
 const report={stage:4,speed_level:1,kind:'evaluation',passed:false,episodes:32,confirmations:0,message:'Success below target',reasons:['Success 50% is below 80%.'],checks:[{label:'Success',actual:'50%',limit:'at least 80%',passed:false}],failure_counts:{minor_table_exit:2,linkage_separation:1},failure_examples:[{seed:8000001,reason:'minor_table_exit',overrun_mm:1.2,outward_m_s:.05}],training_only:true,strict_passed:false,strict_reasons:['Total failure rate exceeds 2%.']};
 const status={stage:5,phase:'training',trained_stage:1,speed_levels:{'5':2,'1':0},speed_level:0,planned_speed_m_s:.65,planned_acceleration_m_s2:1.5,rehearsal:1,gate_report:report,last:{stage:5,success_rate:.9},retention:[{stage:1,reasons:['Settling failed']},{stage:99}],history:[{time:1,kind:'evaluation_failed',stage:4,checks:report.checks,reasons:report.reasons}]};
 await refresh(status);
 assert.match(text('gate-context'),/Stage 5: Slow defense.*speed level 2.*32 episodes/);
 assert.match(text('gate-context'),/last completed decision/);assert.match(text('gate-message'),/^Not passed:/);
 assert.match(text('gate-scope'),/every other required check must still pass/);
 assert.match(text('gate-failures'),/minor table exit: 2.*linkage separation: 1/);
 assert.match(text('gate-examples'),/Seed 8000001.*1.200 mm.*0.050 m\/s/);
 assert.match(text('gate-strict'),/exceeds 2%/);
 assert.equal(elements['gate-checks'].children[0].children.map(x=>x.textContent).join('|'),'Success|50%|at least 80%|Fail');
 assert.match(text('speed'),/Stage 6: Varied defense · speed level 3/);
 assert.match(text('speed'),/Rehearsal settings: Stage 2: Wider · speed level 1/);
 assert.match(text('retention'),/Stage 2: Wider: Settling failed/);assert.match(text('retention'),/Stage 100: name unavailable/);
 assert.match(text('history'),/FAIL — Success: 50%; required at least 80%/);
 stages[5].mode='game';
 await refresh({...status,best:{success_rate:.90625},gate_report:{...report,retained_failures:[{stage:1,counts:{linkage_separation:1},examples:[{seed:8110005,reason:'linkage_separation'}]}]}});
 assert.match(text('gate-examples'),/Retention .*Stage 2: Wider.*linkage separation: 1\nSeed 8110005/);
 assert.equal(elements.metrics.children.length,3);assert.match(text('best'),/90\.6%\./);assert.doesNotMatch(text('best'),/closest distance|\.\./);
 const previous=text('gate-context');await refresh({...status,phase:'demonstrations'});assert.equal(text('gate-context'),previous);
 await refresh({...status,rail_controller_version:1,mechanical_failures:2,gate_report:{...report,episodes:32,mechanical_counts:{major:4,max_major:0,total:4,max_total:3}}});
 assert.match(text('gate-reasons'),/4 major rail or linkage failures \(0 allowed\).*4 total mechanical failures \(3 allowed\)/);
 assert.match(text('recovery'),/Game rail braking enabled.*2\/3 consecutive/);
 await refresh({...status,gate_report:{...report,passed:true,message:'Evaluation passed'}});
 assert.match(text('gate-message'),/^Passed for simulation training only/);
 await refresh({...status,gate_report:{...report,training_only:false,strict_passed:true,strict_reasons:[],passed:true}});
 assert.match(text('gate-scope'),/strict check passed/);assert.equal(text('gate-strict'),'');
 const malicious='<img src=x onerror=alert(1)>';
 await refresh({...status,gate_report:{...report,message:malicious,reasons:[malicious],checks:[{label:malicious,actual:malicious,limit:malicious,passed:false}]}});
 assert.match(text('gate-message'),/<img src=x/);assert.equal(elements['gate-checks'].children[0].children[0].textContent,malicious);
 await refresh({stage:0,phase:'stopped',last:{stage:0,success_rate:'bad'},history:[{kind:'policy_rollback',result:{success_rate:.1}}]});
 assert.equal(elements.metrics.children[0].children[1].textContent,'Not measured');assert.match(text('history'),/policy rollback/);
 await refresh({stage:0,history:[{kind:'demonstration_readiness_failed',checks:[{result:{stage:0,success_rate:.2},retention:[],reasons:['Success too low']}]}]});
 assert.match(text('history'),/"success_rate":0.2/);assert.match(text('history'),/Success too low/);assert.doesNotMatch(text('history'),/UNKNOWN/);
 payload={runs:[],stages,errors:[]};await refresh({});assert.match(text('gate-context'),/No completed gate/);assert.equal(text('speed'),'');
 console.log('PASS progression panel: fresh/legacy/new statuses, persistent gate results, failed and training-only decisions, failure seeds, safe text rendering, stage/rehearsal speed, retention and event checks.');
})().catch(error=>{console.error(error);process.exitCode=1;});
