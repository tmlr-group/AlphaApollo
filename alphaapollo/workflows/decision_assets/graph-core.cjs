/* Ordinary run_workflow graph builder. Apollo source of record: a5571898.
 * Validation messages are translated to English; logic is unchanged.
 * Local checks cover the supported graph language and named resource bindings.
 * Deployment-specific resource options are validated by Apollo before launch.
 */
const graphCore = (() => {
  'use strict';
  const outcomes = {agent:['agent'],verifier:['pass','fail','inconclusive']};
  const conditions = {always:['agent','pass','fail','inconclusive'],passed:['pass'],
    failed:['fail'],inconclusive:['inconclusive'],not_passed:['fail','inconclusive']};
  const verifierFields = ['request_id','problem','candidate','metadata','role','model','tools'];
  const templateFields = verifierFields.concat(['branch_index','feedback','input_id','iteration','previous_output']);
  const supplied = value => value !== undefined && value !== null;
  const fail = (field,message) => {throw new Error(field+': '+message);};

  function object(value, field) {
    if (value === null || typeof value !== 'object' || Array.isArray(value) ||
        ![Object.prototype,null].includes(Object.getPrototypeOf(value))) fail(field,'must be an object');
    return value;
  }
  function schema(value, field, required, optional=[]) {
    object(value,field);
    for(const key of required) if(!Object.hasOwn(value,key)) fail(field,'missing '+key);
    for(const key of Object.keys(value)) if(!required.includes(key)&&!optional.includes(key)) fail(field,'unknown field '+key);
  }
  function array(value,field,nonempty=false) {
    if(!Array.isArray(value) || (nonempty && !value.length)) fail(field,nonempty?'needs at least one item':'must be a list');
    return value;
  }
  function string(value,field,nonempty=true) {
    if(typeof value!=='string'||(nonempty&&!value.trim())) fail(field,'must be a '+(nonempty?'nonempty ':'')+'string');
  }
  function identifier(value,field) {
    string(value,field);
    if(!/^[\p{L}\p{N}_-]+$/u.test(value) || !/[\p{L}\p{N}]/u.test(value)) fail(field,'name may contain only letters, digits, hyphens, or underscores');
  }
  function oneOf(value,choices,field) {
    if(!choices.includes(value)) fail(field,'must be one of '+choices.join(' / '));
  }
  function integer(value,low,high,field) {
    if(!Number.isInteger(value)||value<low||value>high) fail(field,'must be an integer from '+low+' to '+high);
  }
  function validateTemplate(text,field,allowed=templateFields) {
    string(text,field,false);
    for(let i=0;i<text.length;i++) {
      const ch=text[i];
      if(ch!=='{'&&ch!=='}') continue;
      if(ch===text[i+1]) {i++; continue;}
      if(ch==='}') fail(field,'unmatched closing brace');
      const end=text.indexOf('}',i+1);
      if(end<0) fail(field,'missing closing brace');
      const expr=text.slice(i+1,end);
      // Python Formatter accepts "{field:}" as an empty format specification.
      const key=expr.endsWith(':')?expr.slice(0,-1):expr;
      if(!allowed.includes(key)) fail(field,'invalid placeholder '+expr);
      i=end;
    }
  }
  function permitted(list,key,field) {
    if(list===undefined) return;
    const names=Array.isArray(list)?list:Object.keys(object(list,field));
    if(!names.includes(key)) fail(field,'not declared: '+key);
  }
  function keysById(items,where) {
    const result=new Map();
    for(const item of items) {
      object(item,where);
      identifier(item.id,where+'.id');
      if(result.has(item.id)) fail(where,'duplicate name '+item.id);
      result.set(item.id,item);
    }
    return result;
  }

  // A candidate source must execute on EVERY path before the consumer is first
  // reached. Removing the source and testing reachability is equivalent to the
  // strict structural-dominator check in Apollo's graph validator.
  function reachable(origin,adjacency,skip) {
    const seen=new Set(),pending=[origin];
    while(pending.length) {
      const id=pending.pop();
      if(id===skip||seen.has(id)) continue;
      seen.add(id);
      for(const target of adjacency.get(id))pending.push(target);
    }
    return seen;
  }
  function orderedRouting(steps,entry,output,edges) {
    const ids=[...steps.keys()];
    const outgoing=new Map(ids.map(id=>[id,[]]));
    const forward=new Map(ids.map(id=>[id,[]]));
    const reverse=new Map(ids.map(id=>[id,[]]));
    edges.forEach((edge,index)=>{
      if(!steps.has(edge.source)||!steps.has(edge.target)) fail('transitions['+index+']','source and target must be added steps, and the execution path must deliver a result');
      if(edge.source===output) fail('output_step','the output step cannot have outgoing transitions');
      if(steps.get(edge.source).kind==='agent'&&(edge.condition??'always')!=='always')
        fail('transitions['+index+'].condition','agent steps can only use always');
      outgoing.get(edge.source).push(index);forward.get(edge.source).push(edge.target);reverse.get(edge.target).push(edge.source);
    });
    const fromEntry=reachable(entry,forward),toOutput=reachable(output,reverse);
    if(fromEntry.size!==steps.size) fail('entry_step','unreachable steps: '+ids.filter(id=>!fromEntry.has(id)).join(', '));
    if(toOutput.size!==steps.size) fail('output_step','steps that cannot reach the output step: '+ids.filter(id=>!toOutput.has(id)).join(', '));
    for(const [id,step] of steps) {
      const from=step.candidate_from;
      if(supplied(from)&&(!steps.has(from)||steps.get(from).kind!=='agent'||from===id||reachable(entry,forward,from).has(id)))
        fail('steps.'+id+'.candidate_from','must reference an agent step that has completed on every incoming path');
      if(id===output) continue;
      const covered=new Set();
      for(const index of outgoing.get(id)) {
        const edge=edges[index];
        const matched=conditions[edge.condition??'always'].filter(outcome=>outcomes[step.kind].includes(outcome));
        if(matched.every(outcome=>covered.has(outcome))) fail('transitions['+index+']','shadowed by an earlier transition without max_iterations');
        if(!supplied(edge.max_iterations)) for(const outcome of matched) covered.add(outcome);
      }
      const missing=outcomes[step.kind].filter(outcome=>!covered.has(outcome));
      if(missing.length) fail('transitions.'+id,'needs a fallback transition without max_iterations covering '+missing.join('/'));
    }

    // Removing bounded edges must leave a DAG (including agent-only cycles).
    const indegree=new Map(ids.map(id=>[id,0]));
    for(const edge of edges) if(!supplied(edge.max_iterations)) indegree.set(edge.target,indegree.get(edge.target)+1);
    const pending=ids.filter(id=>indegree.get(id)===0);
    let processed=0;
    while(pending.length) {
      const id=pending.pop();processed++;
      for(const index of outgoing.get(id)) {
        const edge=edges[index];
        if(supplied(edge.max_iterations))continue;
        const degree=indegree.get(edge.target)-1;
        indegree.set(edge.target,degree);
        if(degree===0)pending.push(edge.target);
      }
    }
    if(processed!==ids.length) fail('transitions','contains a cycle without max_iterations');

    // Apollo also rejects routes that could never be taken after priority and
    // bounded counters are applied (including a one-time edge shadowing a
    // fallback from a step that can never be revisited).
    if(!edges.length) return;
    const routes=new Set(),visited=new Set(),states=[[entry,new Map()]];
    while(states.length) {
      const [id,counts]=states.pop();
      const stateKey=JSON.stringify([id,[...counts.entries()].sort((a,b)=>a[0]-b[0])]);
      if(visited.has(stateKey))continue;
      if(visited.size>=100000) fail('transitions','exceeds the Apollo limit of 100000 routing states');
      visited.add(stateKey);
      for(const outcome of outcomes[steps.get(id).kind]) {
        const index=outgoing.get(id).find(i=>{
          const edge=edges[i];
          return (!supplied(edge.max_iterations)||(counts.get(i)||0)<edge.max_iterations) &&
                 conditions[edge.condition??'always'].includes(outcome);
        });
        if(index===undefined)continue;
        routes.add(index);
        if(routes.size===edges.length)return;
        const edge=edges[index];
        let nextCounts=counts;
        if(supplied(edge.max_iterations)) {
          nextCounts=new Map(counts);
          nextCounts.set(index,(counts.get(index)||0)+1);
        }
        states.push([edge.target,nextCounts]);
      }
    }
    fail('transitions','transitions that can never fire in the declared order and iteration limits: '+edges.map((_,i)=>i).filter(i=>!routes.has(i)).join(', '));
  }

  function compileWorkflow(plan,catalog={}) {
    schema(plan,'plan',['name','roles','steps','entry_step','output_step','transitions'],['ensemble']);
    schema(catalog,'catalog',[],['runtimes','verifiers','prompts','tools']);
    identifier(plan.name,'name');
    const roles=keysById(array(plan.roles,'roles',true),'roles');
    const stepDrafts=keysById(array(plan.steps,'steps',true),'steps');
    if(!stepDrafts.has(plan.entry_step)||!stepDrafts.has(plan.output_step))fail('entry_step / output_step','must each name a defined step');
    for(const role of roles.values()) {
      const field='roles.'+role.id;
      schema(role,field,['id','kind','target'],['prompt_ref','system_prompt','tools','input_template','model','output_format']);
      oneOf(role.kind,['agent','verifier'],field+'.kind');identifier(role.target,field+'.target');
      permitted(role.kind==='agent'?catalog.runtimes:catalog.verifiers,role.target,field+'.target');
      if(supplied(role.prompt_ref)) {
        string(role.prompt_ref,field+'.prompt_ref');permitted(catalog.prompts,role.prompt_ref,field+'.prompt_ref');
        if(supplied(role.system_prompt)||supplied(role.input_template)) fail(field,'use either prompt_ref or inline prompts, not both');
      } else if(role.kind==='agent'&&!supplied(role.system_prompt))fail(field,'agent roles need prompt_ref or system_prompt');
      if(supplied(role.system_prompt))string(role.system_prompt,field+'.system_prompt',false);
      if(supplied(role.model))string(role.model,field+'.model');
      if(supplied(role.input_template))validateTemplate(role.input_template,field+'.input_template');
      if(supplied(role.output_format)) {
        if(role.kind==='agent')fail(field+'.output_format','applies only to model verifiers');
        string(role.output_format,field+'.output_format');
        oneOf(role.output_format.trim().toLowerCase().replaceAll('_','-'),['json','verdict-line'],field+'.output_format');
      }
      if(role.tools!==undefined) {
        const tools=array(role.tools,field+'.tools');
        if(new Set(tools).size!==tools.length)fail(field+'.tools','tools must not repeat');
        for(const t of tools){identifier(t,field+'.tools');permitted(catalog.tools,t,field+'.tools');}
      }
    }
    const used=new Set();
    const steps=plan.steps.map(d=>{
      const field='steps.'+d.id,role=roles.get(d.role);
      schema(d,field,['id','role'],['candidate_from','input_template']);
      if(!role)fail(field+'.role','unknown role '+d.role);
      used.add(role.id);
      if(supplied(d.input_template)){
        if(role.kind==='verifier'||supplied(role.prompt_ref))fail(field+'.input_template','verifier steps and steps bound to prompt_ref cannot override the input template');
        validateTemplate(d.input_template,field+'.input_template');
      }
      if(supplied(d.candidate_from))identifier(d.candidate_from,field+'.candidate_from');
      return {id:d.id,kind:role.kind,role:role.id,...(supplied(d.input_template)?{input_template:d.input_template}:{}),
              ...(supplied(d.candidate_from)?{candidate_from:d.candidate_from}:{}),...(d.id===plan.output_step?{output:true}:{})};
    });
    for(const id of roles.keys())if(!used.has(id))fail('roles.'+id,'is not used by any step');
    if(!steps.some(s=>s.kind==='agent'))fail('workflow','needs at least one agent step that produces a candidate');
    const edges=array(plan.transitions,'transitions').map((e,i)=>{
      const field='transitions['+i+']';
      schema(e,field,['source','target'],['condition','max_iterations']);
      identifier(e.source,field+'.source');identifier(e.target,field+'.target');
      if(e.condition!==undefined)oneOf(e.condition,Object.keys(conditions),field+'.condition');
      if(supplied(e.max_iterations))integer(e.max_iterations,1,100,field+'.max_iterations');
      return {...e};
    });
    orderedRouting(new Map(steps.map(s=>[s.id,s])),plan.entry_step,plan.output_step,edges);
    if(supplied(plan.ensemble)){
      schema(plan.ensemble,'ensemble',['replicas','strategy'],['selection_key']);
      integer(plan.ensemble.replicas,2,64,'ensemble.replicas');
      oneOf(plan.ensemble.strategy,['first','majority_vote'],'ensemble.strategy');
      if(plan.ensemble.selection_key!==undefined)oneOf(plan.ensemble.selection_key,['exact_text','declared_answer'],'ensemble.selection_key');
    }
    return structuredClone({version:1,name:plan.name,roles:plan.roles.map(({kind,...role})=>role),steps,
                            entry_step:plan.entry_step,transitions:edges,...(supplied(plan.ensemble)?{ensemble:plan.ensemble}:{})});
  }

  function validateMemory(memory,workflow,env) {
    if(!supplied(memory))return;
    const mode=memory.mode??'working',adapter=memory.adapter??'verification';
    oneOf(mode,['working','persistent'],'memory.mode');
    oneOf(adapter,['verification','unified','robotics','math'],'memory.adapter');
    oneOf(memory.profile??'semantic',['semantic','semantic_lexical','scratchpad','full'],'memory.profile');
    integer(memory.top_k??3,1,20,'memory.top_k');
    if('cross_run' in memory && typeof memory.cross_run!=='boolean')fail('memory.cross_run','must be a boolean');
    if(mode==='persistent'){
      string(memory.persistent_backend,'memory.persistent_backend');
      object(memory.persistent_config,'memory.persistent_config');
    }else if(memory.cross_run || supplied(memory.persistent_backend)||supplied(memory.persistent_config)){
      fail('memory.mode','cross-run or persistent storage options require persistent');
    }
    const o=object(memory.options??{},'memory.options');
    if(adapter!=='math'){
      if(Object.keys(o).length)fail('memory.options','this field is currently supported only by the math adapter');
      return;
    }
    if(env!=='circle_packing'||workflow.steps.some(s=>s.kind!=='agent')||memory.cross_run)
      fail('memory.adapter','math requires circle_packing, only agent steps, and cross_run disabled');
    oneOf(workflow.name,['math_topk','math_best_of_n','math_beam_search','math_openevolve_native','math_adaevolve'],'workflow.name');
    schema(o,'memory.options',['initial_program_path'],['candidate_budget','num_context_programs','max_context_chars','retry_times','random_seed','database']);
    string(o.initial_program_path,'memory.options.initial_program_path');
    for(const [key,lo,hi] of [['candidate_budget',1,1000],['num_context_programs',0,64],['max_context_chars',1000,2000000],['retry_times',1,10]])
      if(key in o)integer(o[key],lo,hi,'memory.options.'+key);
    if('database' in o)object(o.database,'memory.options.database');
  }

  // Native catalog projections from setup/composition.py at this editor's pinned
  // Apollo revision. A provided Environment supplies its own ToolSpec catalog.
  const readOnlyTools=['ls','read','grep','calculate'];
  const localTools={local_readonly:readOnlyTools,local_scoped:[...readOnlyTools,'edit','run_tests'],
    local_python:[...readOnlyTools,'run_python']};
  const reginaTools=['regina_inspect','regina_propose_or_apply'];
  const hostMathTools=[...reginaTools,'cgal_surface_remesh','matlab_execute','sage_execute'];
  const standardTools=['read','bash','edit','write','grep','find','ls','python_execute',
    'web_search','web_fetch',...hostMathTools];
  function validateEnvironmentGrants(host,rt,grants,field){
    const env=host.environment.type;
    if(env==='provided')return;
    const regina=env==='default'&&host.environment.options?.tool_executor==='regina';
    const tools=localTools[env]??(regina?reginaTools:standardTools);
    const directBridge=rt.type==='external'&&(env==='none'||rt.options.environment_mode==='final_response_with_tools');
    for(const tool of grants){
      if(!tools.includes(tool))fail(field,env+' environment has no grantable tool '+tool);
      if(!regina&&!directBridge&&hostMathTools.includes(tool))fail(field,tool+' requires a dedicated tool executor or an external tool bridge');
    }
  }

  // Host controls transport and filesystem identity. Here we enforce local
  // profile *topology* and declared grants; the native loader owns the device,
  // artifact, model descriptor, transport and input-count checks.
  function validateLocalProfile(host,wf,rt,grants) {
    const b=rt.options.backend?.options;
    if(!supplied(b?.local_profile))return;
    const p=object(b.local_profile,'backend.options.local_profile');
    const modes={read_only_tools:'local_readonly',scoped_tools:'local_scoped',approved_python:'local_python'};
    if(supplied(p.mode)&&!Object.hasOwn(modes,p.mode))fail('local_profile.mode','unknown mode');
    const env=modes[p.mode]??'text_only',exe=host.execution??{},role=wf.roles[0];
    if(Object.keys(host.runtimes).length!==1||wf.roles.length!==1||wf.steps.length!==1||wf.steps[0].kind!=='agent'||
       wf.transitions.length||Object.keys(host.verifiers).length||supplied(host.memory)||supplied(host.scoring)||wf.ensemble||
       (exe.samples??1)!==1||(exe.concurrency??1)!==1||supplied(exe.limit)||host.environment.type!==env)
      fail('backend.options.local_profile','requires the matching local environment, one runtime, one role, one agent step, and no memory, scoring, verification, or whole-graph samples');
    string(p.served_model,'local_profile.served_model');
    if(p.served_model!==rt.options.model || (role.model&&role.model!==p.served_model))fail('local_profile.served_model','must match the role and runtime model');
    if(env==='text_only'){
      if(grants.size)fail('local_profile','text-only mode cannot grant tools');
    }else{
      const tools=localTools[env];
      if(!grants.size||[...grants].some(t=>!tools.includes(t)))fail('local_profile','tool modes require a nonempty grant supported by this environment');
      integer(rt.options.max_turns??1,2,4,'local_profile.max_turns');
      if((b.max_concurrency??1)!==1)fail('local_profile.max_concurrency','tool modes require concurrency 1');
    }
  }

  function compileRun(plan,host,catalog={}) {
    schema(host,'host',['dataset','output','environment','runtimes','verifiers'],['version','defaults','memory','execution','scoring','grading']);
    if(host.version!==undefined&&host.version!==1)fail('host.version','ordinary workflows use version 1');
    if(supplied(host.grading))fail('host.grading','ordinary workflows do not support this resource');
    if(host.defaults!==undefined && JSON.stringify(host.defaults)!=='["_self_"]')fail('host.defaults','use pre-composed host resources; only _self_ is supported');
    schema(host.dataset,'dataset',['path'],['format','split','input_key','id_key','metadata_keys',
      'task_payload_path','task_payload_format','task_payload_key','task_payload_envelope']);
    string(host.dataset.path,'dataset.path');
    schema(host.output,'output',['directory'],['format']);string(host.output.directory,'output.directory');
    if(supplied(host.execution))schema(host.execution,'execution',[],['mode','samples','seed','limit','concurrency','resume']);
    if(supplied(host.memory))schema(host.memory,'memory',[],['mode','adapter','top_k','profile','cross_run','persistent_backend','persistent_config','options']);
    schema(host.environment,'environment',['type'],['options']);
    if(supplied(host.environment.options))object(host.environment.options,'environment.options');
    const env=host.environment.type;
    oneOf(env,['default','none','text_only','local_readonly','local_scoped','local_python','circle_packing','provided'],'environment.type');
    const envOptions=host.environment.options??{};
    if(['text_only','none'].includes(env))schema(envOptions,'environment.options',[]);
    if(env==='default'){
      schema(envOptions,'environment.options',[],['max_steps','max_tool_calls','max_observation_stream_bytes','tool_timeout_s',
        'execution_mode','feedback_mode','enable_python_code','tool_executor']);
      if('enable_python_code' in envOptions && typeof envOptions.enable_python_code!=='boolean')
        fail('environment.options.enable_python_code','must be a boolean');
      if(supplied(envOptions.tool_executor))oneOf(envOptions.tool_executor,['regina'],'environment.options.tool_executor');
      if(envOptions.tool_executor==='regina'&&envOptions.enable_python_code)
        fail('environment.options','the Regina executor cannot also enable implicit Python');
    }
    const workflow=compileWorkflow(plan,catalog);
    validateMemory(host.memory,workflow,env);
    if(env==='provided'){
      schema(envOptions,'environment.options',['identity']);object(envOptions.identity,'environment.options.identity');
      if(!Object.keys(envOptions.identity).length||supplied(host.scoring)||supplied(host.dataset.task_payload_path))
        fail('environment.type','provided needs a nonempty identity and no private scoring or task_payload');
    }
    const runtimes=object(host.runtimes,'runtimes'),verifiers=object(host.verifiers,'verifiers');
    for(const [key,r] of Object.entries(runtimes)){
      identifier(key,'runtimes');schema(r,'runtimes.'+key,['type','options']);
      object(r.options,'runtimes.'+key+'.options');oneOf(r.type,['alphaapollo','external'],'runtimes.'+key+'.type');
      string(r.options.model,'runtimes.'+key+'.options.model');
      if(r.type==='alphaapollo'){
        schema(r.options,'runtimes.'+key+'.options',['backend','model'],['sampling','max_turns','tools','image_history_messages']);
        schema(r.options.backend,'runtimes.'+key+'.options.backend',['type'],['options']);
        oneOf(r.options.backend.type,['codex_subscription','fake','openai_compatible'],'runtimes.'+key+'.options.backend.type');
        const b=r.options.backend.options??{};
        object(b,'backend.options');
        if(supplied(r.options.image_history_messages))integer(r.options.image_history_messages,1,Number.MAX_SAFE_INTEGER,'options.image_history_messages');
        if(supplied(r.options.max_turns))integer(r.options.max_turns,1,Number.MAX_SAFE_INTEGER,'options.max_turns');
        if(supplied(r.options.sampling))schema(r.options.sampling,'sampling',[],['temperature','max_tokens','top_p','seed','tool_choice','provider_options']);
      }else{
        schema(r.options,'runtimes.'+key+'.options',['agent','model'],['concurrency','workspace_root','workspace_binding_identity','keep_workspaces','candidate_file','reuse_workspace','post_termination_grace_s','session','tools','reuse_session','tool_result_feedback','max_observation_stream_bytes','environment_mode','workspace_tool_image']);
        string(r.options.agent,'runtimes.'+key+'.options.agent');
        if(supplied(r.options.session))object(r.options.session,'runtimes.'+key+'.options.session');
        for(const flag of ['reuse_session','reuse_workspace','keep_workspaces'])
          if(flag in r.options && typeof r.options[flag]!=='boolean')fail('options.'+flag,'must be a boolean');
        if(r.options.reuse_session && !r.options.reuse_workspace)
          fail('options.reuse_session','Session reuse requires reuse_workspace');
        if(r.options.reuse_session && !['codex','pi'].includes(r.options.agent))
          fail('options.reuse_session','Session reuse requires Codex or Pi');
        if('tool_result_feedback' in r.options)oneOf(r.options.tool_result_feedback,['raw','guided'],'options.tool_result_feedback');
        const file=r.options.candidate_file;
        if(supplied(file)&&(typeof file!=='string'||!file.trim()||['.','..'].includes(file)||/[\/\\\x00]/.test(file)))
          fail('runtimes.'+key+'.candidate_file','only a single workspace file name is allowed');
      }
      if(r.options.tools!==undefined) for(const t of array(r.options.tools,'runtimes.'+key+'.tools')){
        identifier(t,'runtimes.'+key+'.tools');permitted(catalog.tools,t,'runtimes.'+key+'.tools');
      }
    }
    for(const [key,v] of Object.entries(verifiers)){
      identifier(key,'verifiers');schema(v,'verifiers.'+key,['type'],['options']);oneOf(v.type,['agent','lean4','custom'],'verifiers.'+key);
      if(v.options!==undefined)object(v.options,'verifiers.'+key+'.options');
      if(v.type==='agent'){
        schema(v.options,'verifiers.'+key+'.options',['runtime']);
        permitted(runtimes,v.options.runtime,'verifiers.'+key+'.options.runtime');
      }else if(v.type==='custom')string(v.options?.name,'verifiers.'+key+'.options.name');
    }
    const referenced=new Map(),verifierRole=new Map();
    for(const role of plan.roles){
      let target=role.target;
      if(role.kind==='verifier'){
        permitted(verifiers,target,'roles.'+role.id+'.target');
        if(verifierRole.has(target))fail('verifiers.'+target,'two verifier roles cannot share one verifier resource; several steps may share one role');
        verifierRole.set(target,role.id);
        const v=verifiers[target];
        if(v.type!=='agent'){
          if(['system_prompt','prompt_ref','input_template','model','output_format'].some(k=>supplied(role[k]))||role.tools?.length)
            fail('roles.'+role.id,'deterministic verifiers cannot set a model, prompt, output format, or tools');
          continue;
        }
        if(!supplied(role.output_format))fail('roles.'+role.id+'.output_format','choose json or verdict-line');
        const prompt=supplied(role.prompt_ref)&&catalog.prompts&&!Array.isArray(catalog.prompts)
          ? catalog.prompts[role.prompt_ref] : null;
        if(!supplied(role.prompt_ref)||prompt){
          const system=prompt?prompt.system:role.system_prompt;
          const template=prompt?prompt.input_template:role.input_template;
          string(system,'roles.'+role.id+'.system_prompt');
          string(template,'roles.'+role.id+'.input_template');
          validateTemplate(template,'roles.'+role.id+'.input_template',verifierFields);
        }
        target=v.options.runtime;
      }
      permitted(runtimes,target,'roles.'+role.id+'.target');
      if(!referenced.has(target))referenced.set(target,new Set(runtimes[target].options.tools??[]));
      for(const tool of role.tools??[])referenced.get(target).add(tool);
    }
    for(const [name,grants] of referenced){
      const rt=runtimes[name];
      validateLocalProfile(host,workflow,rt,grants);
      validateEnvironmentGrants(host,rt,grants,'runtimes.'+name+'.tools');
      if(rt.type==='external'){
        const mode=rt.options.environment_mode??'tool_loop';
        oneOf(mode,['tool_loop','final_response','final_response_with_tools'],'environment_mode');
        const agent=rt.options.agent;
        if(agent==='fake' && grants.size)fail('options.tools','the scripted fake session does not support tool bridging');
        if(mode==='final_response')oneOf(agent,['codex','claude_code','pi','codex_via_pi'],'options.agent');
        if(mode==='final_response_with_tools')oneOf(agent,['codex','claude_code','pi'],'options.agent');
        if(agent==='codex_app_server' && (env==='none'||!grants.size||rt.options.reuse_workspace||rt.options.session?.tools!==undefined))
          fail('options.agent','codex_app_server requires environment tools and a fresh workspace, with grants from role or runtime tools');
        if(mode!=='tool_loop'&&(env!=='circle_packing'||host.memory?.adapter!=='math'))
          fail('environment_mode','final-response modes require the circle_packing environment and math memory');
        if((mode==='final_response'&&grants.size)||(mode==='final_response_with_tools'&&!grants.size))
          fail('options.tools','tool grants are incompatible with the selected final-response mode');
        if(supplied(rt.options.candidate_file)&&env!=='none')fail('options.candidate_file','workspace file submission requires environment.type none');
        if(Object.hasOwn(rt.options,'tool_result_feedback')&&!grants.size)
          fail('options.tool_result_feedback','needs at least one usable Apollo tool grant');
        if('max_observation_stream_bytes' in rt.options && (!grants.size||env!=='none'||rt.options.environment_mode==='final_response_with_tools'))
          fail('options.max_observation_stream_bytes','configurable only for a direct tool bridge with tool grants');
      }
      if(env==='none' && rt.type==='alphaapollo')fail('environment.type','none applies only to runtimes that manage their own execution loop');
      if(env==='provided' && rt.type!=='alphaapollo')fail('environment.type','provided requires the native runtime and a host binding');
      if((env==='text_only'||env==='circle_packing') && grants.size && !(rt.type==='external'&&rt.options.environment_mode==='final_response_with_tools'))
        fail('runtimes.'+name+'.tools','the current environment does not accept these tool grants');
      if(rt.type==='alphaapollo'&&!grants.size&&supplied(rt.options.sampling?.tool_choice))fail('runtimes.'+name+'.sampling.tool_choice','the current runtime has no tools to choose from');
    }
    const config=structuredClone({...host,version:1,workflow});
    // The host's optional _self_ marker is consumed during composition.
    delete config.defaults;
    return config;
  }
  function dump(value) {
    // Quoted keys and strings survive both the host's YAML 1.2 and PyYAML's
    // YAML 1.1 implicit booleans. Keep mapping/list structure legible in a diff.
    const lines=[];
    function write(obj,indent,prefix) {
      const pad=' '.repeat(indent), complex=obj!==null&&typeof obj==='object'&&Object.keys(obj).length>0;
      if(!complex){
        if(typeof obj==='number'&&!Number.isFinite(obj))fail('YAML','numbers must be finite');
        const encoded=JSON.stringify(obj);
        if(encoded===undefined)fail('YAML','undefined values are not supported');
        lines.push(pad+prefix+(prefix?' ':'')+encoded);
        return;
      }
      if(prefix){lines.push(pad+prefix);indent+=2;}
      if(Array.isArray(obj)){for(const item of obj)write(item,indent,'-');}
      else{for(const [key,item] of Object.entries(obj))write(item,indent,JSON.stringify(key)+':');}
    }
    write(value,0,'');return lines.join('\n')+'\n';
  }
  return {compileWorkflow,compileRun,dump};
})();
if(typeof module!=='undefined'&&module.exports)module.exports=graphCore;
