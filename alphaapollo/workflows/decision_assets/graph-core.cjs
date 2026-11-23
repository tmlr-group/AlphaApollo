/* Ordinary run_workflow graph builder. Apollo source of record: a5571898.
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
  const fail = (field,message) => {throw new Error(field+'：'+message);};

  function object(value, field) {
    if (value === null || typeof value !== 'object' || Array.isArray(value) ||
        ![Object.prototype,null].includes(Object.getPrototypeOf(value))) fail(field,'应为对象');
    return value;
  }
  function schema(value, field, required, optional=[]) {
    object(value,field);
    for(const key of required) if(!Object.hasOwn(value,key)) fail(field,'缺少 '+key);
    for(const key of Object.keys(value)) if(!required.includes(key)&&!optional.includes(key)) fail(field,'未知字段 '+key);
  }
  function array(value,field,nonempty=false) {
    if(!Array.isArray(value) || (nonempty && !value.length)) fail(field,nonempty?'至少需要一项':'应为列表');
    return value;
  }
  function string(value,field,nonempty=true) {
    if(typeof value!=='string'||(nonempty&&!value.trim())) fail(field,'应为'+(nonempty?'非空':'')+'字符串');
  }
  function identifier(value,field) {
    string(value,field);
    if(!/^[\p{L}\p{N}_-]+$/u.test(value) || !/[\p{L}\p{N}]/u.test(value)) fail(field,'名称只能包含字母、数字、横线或下划线');
  }
  function oneOf(value,choices,field) {
    if(!choices.includes(value)) fail(field,'可选值为 '+choices.join(' / '));
  }
  function integer(value,low,high,field) {
    if(!Number.isInteger(value)||value<low||value>high) fail(field,'应为 '+low+'–'+high+' 的整数');
  }
  function validateTemplate(text,field,allowed=templateFields) {
    string(text,field,false);
    for(let i=0;i<text.length;i++) {
      const ch=text[i];
      if(ch!=='{'&&ch!=='}') continue;
      if(ch===text[i+1]) {i++; continue;}
      if(ch==='}') fail(field,'单独的右花括号');
      const end=text.indexOf('}',i+1);
      if(end<0) fail(field,'缺少右花括号');
      const expr=text.slice(i+1,end);
      // Python Formatter accepts "{field:}" as an empty format specification.
      const key=expr.endsWith(':')?expr.slice(0,-1):expr;
      if(!allowed.includes(key)) fail(field,'无效占位符 '+expr);
      i=end;
    }
  }
  function permitted(list,key,field) {
    if(list===undefined) return;
    const names=Array.isArray(list)?list:Object.keys(object(list,field));
    if(!names.includes(key)) fail(field,'未登记 '+key);
  }
  function keysById(items,where) {
    const result=new Map();
    for(const item of items) {
      object(item,where);
      identifier(item.id,where+'.id');
      if(result.has(item.id)) fail(where,'名称重复 '+item.id);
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
      if(!steps.has(edge.source)||!steps.has(edge.target)) fail('transitions['+index+']','起点和目标必须是已添加的步骤，且执行路径须交付结果');
      if(edge.source===output) fail('output_step','终点不能有出边');
      if(steps.get(edge.source).kind==='agent'&&(edge.condition??'always')!=='always')
        fail('transitions['+index+'].condition','agent 步骤只能使用 always');
      outgoing.get(edge.source).push(index);forward.get(edge.source).push(edge.target);reverse.get(edge.target).push(edge.source);
    });
    const fromEntry=reachable(entry,forward),toOutput=reachable(output,reverse);
    if(fromEntry.size!==steps.size) fail('entry_step','不可达步骤 '+ids.filter(id=>!fromEntry.has(id)).join(', '));
    if(toOutput.size!==steps.size) fail('output_step','无法到达终点的步骤 '+ids.filter(id=>!toOutput.has(id)).join(', '));
    for(const [id,step] of steps) {
      const from=step.candidate_from;
      if(supplied(from)&&(!steps.has(from)||steps.get(from).kind!=='agent'||from===id||reachable(entry,forward,from).has(id)))
        fail('steps.'+id+'.candidate_from','须引用所有进入路径上已经完成的 agent 步骤');
      if(id===output) continue;
      const covered=new Set();
      for(const index of outgoing.get(id)) {
        const edge=edges[index];
        const matched=conditions[edge.condition??'always'].filter(outcome=>outcomes[step.kind].includes(outcome));
        if(matched.every(outcome=>covered.has(outcome))) fail('transitions['+index+']','被前面的无次数限制边遮蔽');
        if(!supplied(edge.max_iterations)) for(const outcome of matched) covered.add(outcome);
      }
      const missing=outcomes[step.kind].filter(outcome=>!covered.has(outcome));
      if(missing.length) fail('transitions.'+id,'需要覆盖 '+missing.join('/')+' 的无次数限制后备边');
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
    if(processed!==ids.length) fail('transitions','有不含次数上限的环路');

    // Apollo also rejects routes that could never be taken after priority and
    // bounded counters are applied (including a one-time edge shadowing a
    // fallback from a step that can never be revisited).
    if(!edges.length) return;
    const routes=new Set(),visited=new Set(),states=[[entry,new Map()]];
    while(states.length) {
      const [id,counts]=states.pop();
      const stateKey=JSON.stringify([id,[...counts.entries()].sort((a,b)=>a[0]-b[0])]);
      if(visited.has(stateKey))continue;
      if(visited.size>=100000) fail('transitions','超过 Apollo 的 100000 个路由状态上限');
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
    fail('transitions','有向边无法按指定次序与次数实际触发：'+edges.map((_,i)=>i).filter(i=>!routes.has(i)).join(', '));
  }

  function compileWorkflow(plan,catalog={}) {
    schema(plan,'plan',['name','roles','steps','entry_step','output_step','transitions'],['ensemble']);
    schema(catalog,'catalog',[],['runtimes','verifiers','prompts','tools']);
    identifier(plan.name,'name');
    const roles=keysById(array(plan.roles,'roles',true),'roles');
    const stepDrafts=keysById(array(plan.steps,'steps',true),'steps');
    if(!stepDrafts.has(plan.entry_step)||!stepDrafts.has(plan.output_step))fail('entry_step / output_step','必须各指定一个已定义的步骤');
    for(const role of roles.values()) {
      const field='roles.'+role.id;
      schema(role,field,['id','kind','target'],['prompt_ref','system_prompt','tools','input_template','model','output_format']);
      oneOf(role.kind,['agent','verifier'],field+'.kind');identifier(role.target,field+'.target');
      permitted(role.kind==='agent'?catalog.runtimes:catalog.verifiers,role.target,field+'.target');
      if(supplied(role.prompt_ref)) {
        string(role.prompt_ref,field+'.prompt_ref');permitted(catalog.prompts,role.prompt_ref,field+'.prompt_ref');
        if(supplied(role.system_prompt)||supplied(role.input_template)) fail(field,'prompt_ref 和内联提示必须二选一');
      } else if(role.kind==='agent'&&!supplied(role.system_prompt))fail(field,'生成角色需要 prompt_ref 或 system_prompt');
      if(supplied(role.system_prompt))string(role.system_prompt,field+'.system_prompt',false);
      if(supplied(role.model))string(role.model,field+'.model');
      if(supplied(role.input_template))validateTemplate(role.input_template,field+'.input_template');
      if(supplied(role.output_format)) {
        if(role.kind==='agent')fail(field+'.output_format','只适用于模型核验器');
        string(role.output_format,field+'.output_format');
        oneOf(role.output_format.trim().toLowerCase().replaceAll('_','-'),['json','verdict-line'],field+'.output_format');
      }
      if(role.tools!==undefined) {
        const tools=array(role.tools,field+'.tools');
        if(new Set(tools).size!==tools.length)fail(field+'.tools','工具不能重复');
        for(const t of tools){identifier(t,field+'.tools');permitted(catalog.tools,t,field+'.tools');}
      }
    }
    const used=new Set();
    const steps=plan.steps.map(d=>{
      const field='steps.'+d.id,role=roles.get(d.role);
      schema(d,field,['id','role'],['candidate_from','input_template']);
      if(!role)fail(field+'.role','未知角色 '+d.role);
      used.add(role.id);
      if(supplied(d.input_template)){
        if(role.kind==='verifier'||supplied(role.prompt_ref))fail(field+'.input_template','核验步骤或已绑定 prompt_ref 的步骤不可覆写输入模板');
        validateTemplate(d.input_template,field+'.input_template');
      }
      if(supplied(d.candidate_from))identifier(d.candidate_from,field+'.candidate_from');
      return {id:d.id,kind:role.kind,role:role.id,...(supplied(d.input_template)?{input_template:d.input_template}:{}),
              ...(supplied(d.candidate_from)?{candidate_from:d.candidate_from}:{}),...(d.id===plan.output_step?{output:true}:{})};
    });
    for(const id of roles.keys())if(!used.has(id))fail('roles.'+id,'未被任何步骤使用');
    if(!steps.some(s=>s.kind==='agent'))fail('workflow','至少需要一个产生候选的 agent 步骤');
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
    if('cross_run' in memory && typeof memory.cross_run!=='boolean')fail('memory.cross_run','应为布尔值');
    if(mode==='persistent'){
      string(memory.persistent_backend,'memory.persistent_backend');
      object(memory.persistent_config,'memory.persistent_config');
    }else if(memory.cross_run || supplied(memory.persistent_backend)||supplied(memory.persistent_config)){
      fail('memory.mode','跨 run 或持久存储参数要求 persistent');
    }
    const o=object(memory.options??{},'memory.options');
    if(adapter!=='math'){
      if(Object.keys(o).length)fail('memory.options','当前只为 math 适配器提供此字段');
      return;
    }
    if(env!=='circle_packing'||workflow.steps.some(s=>s.kind!=='agent')||memory.cross_run)
      fail('memory.adapter','math 要求 circle_packing、全 agent 步骤且关闭 cross_run');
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
      if(!tools.includes(tool))fail(field,env+' 环境没有可授予的工具 '+tool);
      if(!regina&&!directBridge&&hostMathTools.includes(tool))fail(field,tool+' 需要专用工具执行器或外部工具桥接');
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
    if(supplied(p.mode)&&!Object.hasOwn(modes,p.mode))fail('local_profile.mode','未知模式');
    const env=modes[p.mode]??'text_only',exe=host.execution??{},role=wf.roles[0];
    if(Object.keys(host.runtimes).length!==1||wf.roles.length!==1||wf.steps.length!==1||wf.steps[0].kind!=='agent'||
       wf.transitions.length||Object.keys(host.verifiers).length||supplied(host.memory)||supplied(host.scoring)||wf.ensemble||
       (exe.samples??1)!==1||(exe.concurrency??1)!==1||supplied(exe.limit)||host.environment.type!==env)
      fail('backend.options.local_profile','要求匹配的本地环境、单 runtime、单角色、单 agent 步骤，且关闭记忆、评分、核验和整图副本');
    string(p.served_model,'local_profile.served_model');
    if(p.served_model!==rt.options.model || (role.model&&role.model!==p.served_model))fail('local_profile.served_model','应与角色和 runtime 的模型一致');
    if(env==='text_only'){
      if(grants.size)fail('local_profile','纯文本模式不能授权工具');
    }else{
      const tools=localTools[env];
      if(!grants.size||[...grants].some(t=>!tools.includes(t)))fail('local_profile','工具模式要求该环境支持的非空授权');
      integer(rt.options.max_turns??1,2,4,'local_profile.max_turns');
      if((b.max_concurrency??1)!==1)fail('local_profile.max_concurrency','工具模式要求并发为 1');
    }
  }

  function compileRun(plan,host,catalog={}) {
    schema(host,'host',['dataset','output','environment','runtimes','verifiers'],['version','defaults','memory','execution','scoring','grading']);
    if(host.version!==undefined&&host.version!==1)fail('host.version','普通 workflow 使用版本 1');
    if(supplied(host.grading))fail('host.grading','普通 workflow 不支持此资源');
    if(host.defaults!==undefined && JSON.stringify(host.defaults)!=='["_self_"]')fail('host.defaults','请使用已经组合好的宿主资源；只支持 _self_');
    schema(host.dataset,'dataset',['path'],['format','split','input_key','id_key','metadata_keys',
      'task_payload_path','task_payload_format','task_payload_key','task_payload_envelope']);
    string(host.dataset.path,'dataset.path');
    schema(host.output,'output',['directory'],['format']);string(host.output.directory,'output.directory');
    if(supplied(host.execution))schema(host.execution,'execution',[],['mode','samples','seed','limit','concurrency','resume']);
    if(supplied(host.memory))schema(host.memory,'memory',[],['mode','adapter','top_k','profile','cross_run','persistent_backend','persistent_config','options']);
    schema(host.environment,'environment',['type'],['options']);
    if(supplied(host.environment.options))object(host.environment.options,'environment.options');
    const env=host.environment.type;
    oneOf(env,['default','none','text_only','local_readonly','local_scoped','local_python','appworld','circle_packing','provided'],'environment.type');
    const envOptions=host.environment.options??{};
    if(['text_only','none'].includes(env))schema(envOptions,'environment.options',[]);
    if(env==='default'){
      schema(envOptions,'environment.options',[],['max_steps','max_tool_calls','max_observation_stream_bytes','tool_timeout_s',
        'execution_mode','feedback_mode','enable_python_code','tool_executor']);
      if('enable_python_code' in envOptions && typeof envOptions.enable_python_code!=='boolean')
        fail('environment.options.enable_python_code','应为布尔值');
      if(supplied(envOptions.tool_executor))oneOf(envOptions.tool_executor,['regina'],'environment.options.tool_executor');
      if(envOptions.tool_executor==='regina'&&envOptions.enable_python_code)
        fail('environment.options','Regina 执行器不能同时启用隐式 Python');
    }
    const workflow=compileWorkflow(plan,catalog);
    validateMemory(host.memory,workflow,env);
    if(env==='provided'){
      schema(envOptions,'environment.options',['identity']);object(envOptions.identity,'environment.options.identity');
      if(!Object.keys(envOptions.identity).length||supplied(host.scoring)||supplied(host.dataset.task_payload_path))
        fail('environment.type','provided 需要非空身份并要求没有私有评分或 task_payload');
    }
    if(env==='appworld'){
      schema(envOptions,'environment.options',['root','python_executable','experiment_prefix'],['max_steps','execution_timeout_s','startup_timeout_s','safety_checks']);
      for(const key of ['root','python_executable','experiment_prefix'])string(envOptions[key],'environment.options.'+key);
      if('safety_checks'in envOptions && envOptions.safety_checks!==true)fail('environment.options.safety_checks','AppWorld 要求开启');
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
        schema(r.options,'runtimes.'+key+'.options',['agent','model'],['concurrency','workspace_root','workspace_binding_identity','keep_workspaces','candidate_file','reuse_workspace','post_termination_grace_s','session','tools','reuse_session','tool_result_feedback','max_observation_stream_bytes','environment_mode']);
        string(r.options.agent,'runtimes.'+key+'.options.agent');
        if(supplied(r.options.session))object(r.options.session,'runtimes.'+key+'.options.session');
        for(const flag of ['reuse_session','reuse_workspace','keep_workspaces'])
          if(flag in r.options && typeof r.options[flag]!=='boolean')fail('options.'+flag,'应为布尔值');
        if(r.options.reuse_session && !r.options.reuse_workspace)
          fail('options.reuse_session','Session reuse requires reuse_workspace');
        if(r.options.reuse_session && !['codex','pi'].includes(r.options.agent))
          fail('options.reuse_session','Session reuse requires Codex or Pi');
        if('tool_result_feedback' in r.options)oneOf(r.options.tool_result_feedback,['raw','guided'],'options.tool_result_feedback');
        const file=r.options.candidate_file;
        if(supplied(file)&&(typeof file!=='string'||!file.trim()||['.','..'].includes(file)||/[\/\\\x00]/.test(file)))
          fail('runtimes.'+key+'.candidate_file','仅允许单个工作区文件名');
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
        if(verifierRole.has(target))fail('verifiers.'+target,'两个不同核验角色不能复用同一核验资源；多个步骤可复用同一角色');
        verifierRole.set(target,role.id);
        const v=verifiers[target];
        if(v.type!=='agent'){
          if(['system_prompt','prompt_ref','input_template','model','output_format'].some(k=>supplied(role[k]))||role.tools?.length)
            fail('roles.'+role.id,'确定性核验器不能配置模型、提示、输出格式或工具');
          continue;
        }
        if(!supplied(role.output_format))fail('roles.'+role.id+'.output_format','请选择 json 或 verdict-line');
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
      if(rt.type==='alphaapollo'&&env==='appworld'&&(rt.options.max_turns??6)<(envOptions.max_steps??40))
        fail('runtimes.'+name+'.max_turns','AppWorld 要求模型轮数覆盖环境步数');
      if(rt.type==='external'){
        const mode=rt.options.environment_mode??'tool_loop';
        oneOf(mode,['tool_loop','final_response','final_response_with_tools'],'environment_mode');
        const agent=rt.options.agent;
        if(agent==='fake' && grants.size)fail('options.tools','脚本化 fake session 不支持工具桥接');
        if(mode==='final_response')oneOf(agent,['codex','claude_code','pi','codex_via_pi'],'options.agent');
        if(mode==='final_response_with_tools')oneOf(agent,['codex','claude_code','pi'],'options.agent');
        if(agent==='codex_app_server' && (env==='none'||!grants.size||rt.options.reuse_workspace||rt.options.session?.tools!==undefined))
          fail('options.agent','codex_app_server 要求环境工具、全新工作区，工具授权来自 role 或 runtime 的 tools');
        if(mode!=='tool_loop'&&(env!=='circle_packing'||host.memory?.adapter!=='math'))
          fail('environment_mode','最终回复模式要求 circle_packing 环境和 math 记忆');
        if((mode==='final_response'&&grants.size)||(mode==='final_response_with_tools'&&!grants.size))
          fail('options.tools','工具授权与所选的最终回复模式不兼容');
        if(supplied(rt.options.candidate_file)&&env!=='none')fail('options.candidate_file','工作区文件提交要求 environment.type 为 none');
        if(Object.hasOwn(rt.options,'tool_result_feedback')&&!grants.size)
          fail('options.tool_result_feedback','至少需要一项可用 Apollo 工具授权');
        if('max_observation_stream_bytes' in rt.options && (!grants.size||env!=='none'||rt.options.environment_mode==='final_response_with_tools'))
          fail('options.max_observation_stream_bytes','仅直接工具桥接且具备工具授权时可配置');
      }
      if(env==='none' && rt.type==='alphaapollo')fail('environment.type','none 仅适用于自管执行循环的 runtime');
      if(env==='provided' && rt.type!=='alphaapollo')fail('environment.type','provided 要求原生 runtime 和宿主绑定');
      if((env==='text_only'||env==='circle_packing') && grants.size && !(rt.type==='external'&&rt.options.environment_mode==='final_response_with_tools'))
        fail('runtimes.'+name+'.tools','当前环境不接受这些工具授权');
      if(rt.type==='alphaapollo'&&!grants.size&&supplied(rt.options.sampling?.tool_choice))fail('runtimes.'+name+'.sampling.tool_choice','当前运行资源没有可选工具');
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
        if(typeof obj==='number'&&!Number.isFinite(obj))fail('YAML','需要有限数字');
        const encoded=JSON.stringify(obj);
        if(encoded===undefined)fail('YAML','不支持未定义值');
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
