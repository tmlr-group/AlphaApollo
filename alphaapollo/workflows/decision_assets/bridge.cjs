'use strict';
/* Offline adapter for a bounded host-authored menu. No network calls or command execution. */
const fs = require('node:fs');
const {createHash} = require('node:crypto');
const core = require('./graph-core.cjs');
const OWN = (o,k)=>Object.hasOwn(o,k);
const need = (ok,message)=>{if(!ok)throw Error(message)};
const record = x=>x!==null && typeof x==='object' && !Array.isArray(x);
function shape(value,required,optional=[]) {
  need(record(value),'Expected a JSON object');
  for(const k of required)need(OWN(value,k),'Missing '+k);
  for(const k of Object.keys(value))need(required.includes(k)||optional.includes(k),'Unexpected '+k);
}
const ident = id=>typeof id==='string' && /^[a-z][a-z0-9_]{0,47}$/.test(id) && !['constructor','prototype','__proto__'].includes(id);
function canonical(x) {
  if(Array.isArray(x))return '['+x.map(canonical).join(',')+']';
  if(record(x))return '{'+Object.keys(x).sort().map(k=>JSON.stringify(k)+':'+canonical(x[k])).join(',')+'}';
  if(typeof x==='number'){
    need(Number.isFinite(x),'Decision JSON numbers must be finite');
    need(!Number.isInteger(x)||Number.isSafeInteger(x),'Decision JSON integer exceeds the safe integer range');
  }
  return JSON.stringify(x);
}
const hash=x=>createHash('sha256').update(canonical(x)).digest('hex');
const text=x=>typeof x==='string' && x.trim().length>0;
const limit=4096;
const operations={role:'roles',step:'steps',edge:'transitions'};
function applyOps(plan,ops,host) {
  for(const item of ops){
    if(['environment','memory'].includes(item.op)) {
      shape(item,['op','value']);
      need(item.op==='memory' && item.value===null || record(item.value),'Expected a resource record');
      host[item.op]=structuredClone(item.value);
    } else if(['runtime','verifier'].includes(item.op)) {
      shape(item,['op','id','value']);need(ident(item.id)&&record(item.value),'Expected a named resource');
      host[item.op==='runtime'?'runtimes':'verifiers'][item.id]=structuredClone(item.value);
    } else if(OWN(operations,item.op)){
      shape(item,['op','value']);need(record(item.value),'Expected graph record');
      plan[operations[item.op]].push(structuredClone(item.value));
    } else if(['entry_step','output_step','ensemble'].includes(item.op)){
      shape(item,['op','value']);need(!OWN(plan,item.op),'Duplicate '+item.op);plan[item.op]=structuredClone(item.value);
    } else if(['candidate_from','input_template'].includes(item.op)){
      shape(item,['op','step','value']);const step=plan.steps.find(s=>s.id===item.step);
      need(step && !OWN(step,item.op),'Invalid step or duplicate '+item.op);step[item.op]=item.value;
    } else throw Error('Unknown graph operation: '+item.op);
  }
}
function inspect(contract,task) {
  shape(task,['problem'],['id']);need(text(task.problem),'Public problem text required');
  if(OWN(task,'id'))need(text(task.id),'Task id must be a nonempty string');
  shape(contract,['version','name','model','objective','constraints','host','nodes'],['catalog']);
  need(contract.version===1&&ident(contract.name)&&text(contract.model)&&text(contract.objective),'Bad contract identity');
  need(Array.isArray(contract.constraints)&&contract.constraints.every(text),'Declare public constraints');
  need(record(contract.host)&&!OWN(contract.host,'workflow'),'Host must supply resources only');
  need(Array.isArray(contract.nodes)&&contract.nodes.length>0&&contract.nodes.length<=100,'Invalid node count');
  const past=new Map();
  function condition(expr){
    if(expr===undefined)return;
    need(record(expr),'Malformed condition');
    for(const [key,val] of Object.entries(expr))need(past.get(key)?.has(val),'Condition must refer to a previous permitted choice: '+key);
  }
  for(const n of contract.nodes){
    shape(n,['id','question','options'],['when']);need(ident(n.id)&&!past.has(n.id)&&text(n.question),'Bad or duplicate node');
    condition(n.when);need(Array.isArray(n.options)&&n.options.length>0,'Empty menu: '+n.id);
    const seen=new Set();
    for(const a of n.options){
      shape(a,['id','description','ops'],['when']);need(ident(a.id)&&!seen.has(a.id)&&text(a.description),'Bad or duplicate option');
      condition(a.when);seen.add(a.id);need(Array.isArray(a.ops),'Expected a list of graph operations');
    }
    past.set(n.id,seen);
  }
  // All declared paths are checked before exposing the menu; malformed catalogs fail visibly.
  // Limit bounds offline enumeration, not the number of roles in run_workflow.
  const active=(guard,choices)=>Object.entries(guard||{}).every(([k,v])=>choices[k]===v);
  const leaves=[];
  function explore(i,choices,plan,host) {
    if(i===contract.nodes.length){
      need(leaves.length<limit,'This finite contract exceeds the 4,096-leaf adapter limit');
      try{core.compileRun(plan,host,contract.catalog||{});}
      catch(err){throw Error('Invalid host leaf '+JSON.stringify(choices)+': '+err.message)}
      leaves.push({...choices});return;
    }
    const n=contract.nodes[i];
    if(!active(n.when,choices)){explore(i+1,choices,plan,host);return;}
    const options=n.options.filter(o=>active(o.when,choices));
    need(options.length>0,'No option at '+n.id);
    for(const o of options){
      const next=structuredClone(plan),nextHost=structuredClone(host);
      applyOps(next,o.ops,nextHost);explore(i+1,{...choices,[n.id]:o.id},next,nextHost);
    }
  }
  const empty=()=>({name:contract.name,roles:[],steps:[],transitions:[]});
  const binding=hash({version:'jev-ordinary-graph-v1',contract,task});
  explore(0,{},empty(),structuredClone(contract.host));
  function advance(log) {
    let entries=log;
    if (log!==null) {
      shape(log,['binding','decisions']);need(log.binding===binding,'Log belongs to a different task or resource/menu contract');
      need(Array.isArray(log.decisions),'Expected ordered decisions');entries=log.decisions;
    } else entries=[];
    let i=0;const plan=empty(),host=structuredClone(contract.host),choices={},trace=[];
    for(const n of contract.nodes){
      if(!active(n.when,choices))continue;
      const opts=n.options.filter(o=>active(o.when,choices));
      const key=n.id+'_'+hash({binding,choices,current:n.id}).slice(0,24);
      let selected;
      if(opts.length===1)selected=opts[0];
      else if(i===entries.length){
        const question={type:'choice',instructions:n.question,criteria:Object.fromEntries(opts.map(o=>[o.id,o.description]))};
        const payload={model:contract.model,state:{public_problem:task.problem,objective:contract.objective,
          constraints:contract.constraints,previous:trace.map(x=>({question:x.question,selection:x.description,source:x.source}))},questions:{[key]:question}};
        return {binding,key,id:n.id,request:payload,options:opts.map(o=>o.id),trace};
      }else{
        const e=entries[i++];shape(e,['question','choice','response_sha256']);
        need(e.question===key && /^[0-9a-f]{64}$/.test(e.response_sha256),'Stale or unordered decision');
        selected=opts.find(o=>o.id===e.choice);need(selected,'Choice outside active menu');
      }
      choices[n.id]=selected.id;applyOps(plan,selected.ops,host);
      trace.push({id:n.id,question:n.question,choice:selected.id,description:selected.description,source:opts.length===1?'host_fixed':'model'});
    }
    need(i===entries.length,'Extra choices after terminal node');
    const config=core.compileRun(plan,host,contract.catalog||{});
    const outputRoot=config.output.directory.replace(/\/+$/,'');
    config.output.directory=outputRoot+'/choice-'+hash({binding,choices}).slice(0,24);
    return {binding,trace,plan,config};
  }
  function accept(log,response){
    const pending=advance(log);need(pending.request,'Selection already complete');
    need(record(response)&&response.model===contract.model,'Unexpected model identity');
    need(record(response.answers)&&Object.keys(response.answers).length===1&&OWN(response.answers,pending.key),'Stale or unrelated response question');
    const a=response.answers[pending.key];need(record(a)&&a.type==='choice'&&pending.options.includes(a.choice),'Invalid choice in response');
    return {binding,decisions:[...(log?.decisions||[]),{question:pending.key,choice:a.choice,response_sha256:hash(response)}]};
  }
  return {advance,accept,leafCount:leaves.length,binding};
}
function main(args){
  const [cmd,manifest,taskfile,logfile,responsefile]=args;
  need(['prepare','apply','export'].includes(cmd)&&args.length===(cmd==='apply'?5:4),
       'Usage: node bridge.cjs prepare|apply|export MANIFEST TASK LOG|- [RESPONSE]');
  const load=f=>JSON.parse(fs.readFileSync(f,'utf8'));
  const engine=inspect(load(manifest),load(taskfile)),log=logfile==='-'?null:load(logfile);
  if(cmd==='apply'){console.log(JSON.stringify(engine.accept(log,load(responsefile)),null,2));return}
  const next=engine.advance(log);
  if(cmd==='prepare'){
    if(!next.request){console.error('All applicable decisions have been resolved; use export.');process.exitCode=3;return}
    console.log(JSON.stringify(next.request,null,2));return;
  }
  need(next.config,'Required decision is still unresolved: '+next.id);
  process.stdout.write(core.dump(next.config));
}
module.exports={inspect};
if(require.main===module){try{main(process.argv.slice(2));}catch(err){console.error(err.message);process.exitCode=1;}}
