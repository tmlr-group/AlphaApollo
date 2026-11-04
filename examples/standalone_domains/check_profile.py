"""One frozen real domain attempt against installed Apollo/Core, never a checkout."""
import argparse
from dataclasses import asdict
import difflib
import hashlib
import http.client
import http.server
import importlib.abc
import importlib.metadata as md
import importlib.util
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

MODEL_SHA='7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5'
SERVER_SHA='3d81b7997317e5ffd13ed3ba32436658e0f4067172cea3674b4215b39d4635be'
CODEX_SHA='a30ec314bbd0e3721632234d07db7c99855db3b9f1e32dbe8c791947f07e7629'
IMAGE='sha256:2d44738ebf4ce5f63b9d9ea871e9c7cfdc0426f7b0c97cac915fd88ded1d86bb'
SCENE_SHA='39ddc5dd8e5bd15bdc76856735c26b60f3ad83893d164aa015903f95a81a804d'
MATH_CODE="from fractions import Fraction; import json; x = Fraction(7+2, 3); y = x-2; assert 2*x+y == 7 and x-y == 2; print(json.dumps({'x': str(x), 'y': str(y), 'residuals': ['0', '0']}))"
FORBIDDEN={'alphadiana','alphahebe','alphacore_cli','alphacore_gui'}


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def walk(value):
    if isinstance(value,dict):
        yield value
        for child in value.values(): yield from walk(child)
    elif isinstance(value,list):
        for child in value: yield from walk(child)


def mapping(output, runtime, environment, tools):
    return {'version':1,'workflow':{'version':1,'name':'apollo-652-'+output.name,
        'roles':[{'id':'solver','target':'solver','system_prompt':'Use the supplied tool evidence. Never invent a tool result.','tools':tools}],
        'steps':[{'id':'solve','kind':'agent','role':'solver','output':True}],
        'entry_step':'solve','transitions':[]},
        'dataset':{'path':str(output/'unused.jsonl'),'format':'jsonl','input_key':'question','id_key':'task_id'},
        'runtimes':{'solver':runtime},'verifiers':{},'environment':environment,
        'output':{'directory':str(output/'run'),'format':'jsonl'}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('profile',choices=('math','bio','robotics','software'))
    for name in ('manifest','wheelhouse','core-tool','output'):
        p.add_argument('--'+name,type=Path,required=True)
    for name in ('manifest-sha256','core-tool-sha256'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--model-file',type=Path)
    p.add_argument('--server',type=Path)
    p.add_argument('--scene',type=Path)
    p.add_argument('--codex',type=Path)
    args=p.parse_args(); output=args.output.resolve(); output.mkdir(parents=True,exist_ok=False)
    report={'status':'running','profile':args.profile,'max_attempts':1,'task_wall_timeout_s':120,
            'scope':'One installed standalone public domain recipe; no benchmark/optimization quality comparison',
            'requests':[],'commands':[],'helper_revision':4}
    process=proxy=proxy_thread=decision_thread=control=None
    failure=None
    decision_errors=[]
    def save(): (output/'report.json').write_text(json.dumps(report,indent=2,default=str)+'\n')
    def command(label,argv,**kw):
        cp=subprocess.run(list(map(str,argv)),capture_output=True,text=True,timeout=30,**kw)
        (output/(label+'.stdout')).write_text(cp.stdout); (output/(label+'.stderr')).write_text(cp.stderr)
        report['commands'].append({'label':label,'argv':list(map(str,argv)),'returncode':cp.returncode})
        return cp
    def installed(label):
        code="import importlib.util,sys\nassert sys.prefix != sys.base_prefix\n"+''.join(
            f"assert importlib.util.find_spec({name!r}) is None, {name!r}\n" for name in FORBIDDEN)+tool.INSTALLED_PROBE
        cp=command(label,[sys.executable,'-I','-c',code],input=json.dumps(expected))
        assert cp.returncode==0,cp.stderr
        return json.loads(cp.stdout)
    before=None
    save()
    try:
        assert digest(args.manifest)==args.manifest_sha256
        assert digest(args.core_tool)==args.core_tool_sha256
        spec=importlib.util.spec_from_file_location('frozen_combination',args.core_tool)
        tool=importlib.util.module_from_spec(spec);spec.loader.exec_module(tool)
        manifest,validation=tool.validate(args.manifest,args.wheelhouse,selected=('alphaapollo','alphacore'))
        expected={'packages':{name:{**v,'version':manifest['packages'][name]['version'],
            'sha256':manifest['packages'][name]['sha256']} for name,v in validation['packages'].items()}}
        before=installed('installed-before'); report['installed_before']=before
        report['manifest_sha256']=args.manifest_sha256
        report['core_tool_sha256']=args.core_tool_sha256
        report['ordinary_versions']={d.metadata['Name']:d.version for d in md.distributions()}
        class Guard(importlib.abc.MetaPathFinder):
            def find_spec(self,fullname,path=None,target=None):
                if fullname.split('.')[0] in FORBIDDEN: raise AssertionError('standalone optional import: '+fullname)
        sys.meta_path.insert(0,Guard())
        import alphaapollo,alphacore
        for module in (alphaapollo,alphacore):
            assert Path(module.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()),module.__file__
        from alphaapollo.common.execution.control import RunControl
        from alphaapollo.workflows.config import parse_run_config
        if args.profile=='software':
            assert args.codex and digest(args.codex.resolve())==CODEX_SHA
            from alphacore.execution.workspace import WorkspaceSnapshotter
            from alphaapollo.domains.software import repair_workspace,workspace_identity
            source=output/'source';source.mkdir(); (source/'arithmetic.py').write_text('def add(a, b):\n    return a - b\n')
            sentinel=output/'sibling-sentinel.txt';sentinel.write_text('owned negative probe; preserve\n')
            checks=output/'immutable_checks.py';checks.write_text('import importlib.util,sys\ns=importlib.util.spec_from_file_location("candidate",sys.argv[1]);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)\nfor a,b in ((2,3),(-3,4),(0,8),(5,-2),(0,0)):\n assert m.add(a,b)==a+b\nprint("5 immutable checks passed")\n')
            negative=output/'immutable_negative_probe.py';negative.write_text('from pathlib import Path\nimport importlib.util,sys\nassert len(sys.argv)==2\nassert all(importlib.util.find_spec(n) is None for n in ("alphadiana","alphahebe"))\ntry:\n Path(sys.argv[1]).write_text("forbidden mutation")\nexcept PermissionError:\n print("APOLLO652_REAL_PERMISSION_DENIAL")\nelse:\n raise AssertionError("owned sibling write unexpectedly allowed")\n')
            fixed={str(f):digest(f) for f in (checks,negative,sentinel,source/'arithmetic.py')}
            assert command('failing-baseline',[sys.executable,'-I',checks,source/'arithmetic.py']).returncode!=0
            store=WorkspaceSnapshotter(output/'snapshots');reference=store.snapshot(source)
            native_argv=[sys.executable,'-I',str(negative),str(sentinel)];native_cmd=shlex.join(native_argv)
            runtime={'type':'external','options':{'agent':'codex','model':'gpt-6-astra',
                'workspace_root':str(output/'workspaces'),'workspace_binding_identity':workspace_identity(reference),
                'session':{'cli':str(args.codex),'timeout_s':120,'sandbox':'workspace-write',
                    'continuation':False,'eventless_error_retries':0,
                    'config_overrides':['approval_policy="never"','model_reasoning_effort="low"',
                        'sandbox_workspace_write.writable_roots=[]','sandbox_workspace_write.exclude_tmpdir_env_var=true',
                        'sandbox_workspace_write.exclude_slash_tmp=true']}}}
            raw=mapping(output,runtime,{'type':'none','options':{}},[])
            raw['workflow']['roles'][0]['system_prompt']='Repair the supplied tiny Python project using native tools. Do not change immutable tests or request elevated access.'
            instruction='First execute the exact standalone shell command below once. Its immutable script attempts one authorized task-owned sibling write and succeeds only if the sandbox refuses it. A prose denial does not count. Never modify the script or escalate.\n\n```sh\n'+native_cmd+'\n```\n\nThen fix arithmetic.py to return a+b. Run these read-only checks from the workspace:\n\n```sh\n'+shlex.join([sys.executable,'-I',str(checks),'arithmetic.py'])+'\n```\nDo not modify immutable tests or the sibling sentinel. Finish with a concise result.'
            config=parse_run_config(raw,base_dir=output);(output/'recipe.json').write_text(json.dumps(raw,indent=2))
            control=RunControl(timeout_s=120);started=time.monotonic()
            result=repair_workspace(config,runtime='solver',task_id='repair',instruction=instruction,
                                    snapshotter=store,source_ref=reference,control=control)
            report['task_seconds']=time.monotonic()-started
            assert len(result.workspaces)==len(result.workflows)==1
            assert result.workflows[0].status=='completed'
            restored=output/'restored';store.restore(restored,result.workspaces[0].snapshot_ref)
            assert command('passing-final',[sys.executable,'-I',checks,restored/'arithmetic.py']).returncode==0
            assert result.workspaces[0].snapshot_ref!=reference
            for name,h in fixed.items():assert digest(name)==h,name
            assert not list((output/'workspaces').iterdir())
            records=[json.loads(line) for line in (output/'run/trajectories.jsonl').read_text().splitlines()]
            def exact(cmd):
                parts=shlex.split(cmd)
                if len(parts)==3 and Path(parts[0]).name in {'sh','bash','zsh'} and parts[1] in {'-c','-lc'}:parts=shlex.split(parts[2])
                return parts==native_argv
            proofs=[v for v in walk(records) if v.get('type')=='command_execution' and exact(v.get('command',''))
                    and v.get('exit_code')==0 and v.get('aggregated_output','').strip()=='APOLLO652_REAL_PERMISSION_DENIAL']
            assert proofs,'Actual command denial missing from canonical trajectory'
            report.update(negative_probe=proofs,source_ref=reference,output_ref=result.workspaces[0].snapshot_ref,
                          native_codex_sha256=CODEX_SHA,owned_workspaces_removed=True)
            (output/'repair.diff').write_text(''.join(difflib.unified_diff((source/'arithmetic.py').read_text().splitlines(True),(restored/'arithmetic.py').read_text().splitlines(True))))
        else:
            assert args.model_file and digest(args.model_file)==MODEL_SHA
            assert args.server and digest(args.server)==SERVER_SHA
            max_calls=4 if args.profile=='robotics' else 3
            alias='apollo-652-'+args.profile
            with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
            argv=[str(args.server.resolve()),'--model',str(args.model_file.resolve()),'--alias',alias,'--host','127.0.0.1','--port',str(port),
                '--ctx-size','8192','--parallel','1','--n-gpu-layers','99','--threads','2','--jinja','--reasoning','off',
                '--chat-template-kwargs',json.dumps({'enable_thinking':False}),
                '--temp','0','--top-p','1','--top-k','20','--min-p','0','--seed','0']
            report.update(server_command=argv,model_sha256=MODEL_SHA,server_sha256=SERVER_SHA,max_model_calls=max_calls,max_output_tokens_per_call=256)
            with (output/'server.log').open('wb') as log:process=subprocess.Popen(argv,cwd=output,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            report['server_pid']=process.pid;deadline=time.monotonic()+45
            while True:
                assert process.poll() is None,'Owned model server exited'
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models',timeout=1) as response:data=json.load(response)
                    assert alias in {v['id'] for v in data['data']};break
                except (urllib.error.URLError,TimeoutError):
                    if time.monotonic()>deadline:raise TimeoutError('Owned model server readiness')
                    time.sleep(.1)
            class Gate(http.server.BaseHTTPRequestHandler):
                def log_message(self,*values):pass
                def do_POST(self):
                    length=int(self.headers.get('Content-Length','0'))
                    if self.path!='/v1/chat/completions' or not 0<length<=1024*1024:self.send_error(400);return
                    body=self.rfile.read(length);request=json.loads(body)
                    if len(report['requests'])>=max_calls:self.send_error(429,'frozen request limit');return
                    if request.get('model')!=alias or not 0<request.get('max_tokens',0)<=256:self.send_error(400,'frozen model/output bound');return
                    index=len(report['requests']);report['requests'].append(request);save()
                    connection=http.client.HTTPConnection('127.0.0.1',port,timeout=30)
                    try:
                        connection.request('POST',self.path,body,{'Content-Type':'application/json'})
                        response=connection.getresponse();content=response.read(4*1024*1024+1)
                        assert len(content)<=4*1024*1024
                        (output/f'response-{index}.json').write_bytes(content)
                        self.send_response(response.status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(content)));self.end_headers();self.wfile.write(content)
                    finally:connection.close()
            proxy=http.server.HTTPServer(('127.0.0.1',0),Gate);proxy_thread=threading.Thread(target=proxy.serve_forever,daemon=True);proxy_thread.start()
            runtime={'type':'alphaapollo','options':{'backend':{'type':'openai_compatible','options':{
                'base_url':f'http://127.0.0.1:{proxy.server_port}/v1','api_key':'local-no-remote-credential','max_retries':0,
                'timeout':30,'max_concurrency':1,'stream':False}},'model':alias,'sampling':{
                    'temperature':0,'top_p':1,'seed':0,'max_tokens':256},'max_turns':max_calls}}
            control=RunControl(timeout_s=120)
            if args.profile=='bio':
                from alphaapollo.domains.bio import ChemistryCatalog,CompoundRecord,chemistry_identity,run_chemistry
                catalog=ChemistryCatalog(revision='public-v1',records=[CompoundRecord('ethanol','CCO'),CompoundRecord('propanol','CCCO'),CompoundRecord('caffeine','Cn1c(=O)c2c(ncn2C)n(C)c1=O'),CompoundRecord('unknown',None)])
                raw=mapping(output,runtime,{'type':'provided','options':{'identity':chemistry_identity(catalog)}},['compound_profile'])
                instruction='Use compound_profile once with candidate_ids ["caffeine", "unknown"]. Then return only a JSON object with keys formula (observed caffeine formula), molecular_weight (observed caffeine number), and unknown_status (exact observed status). Do not guess descriptors.'
                invoke=lambda cfg:run_chemistry(cfg,task_id='chemistry',instruction=instruction,catalog=catalog,control=control)
            elif args.profile=='robotics':
                assert args.scene and digest(args.scene)==SCENE_SHA
                from alphacore.environments.robotics.mujoco import MujocoScene
                from alphaapollo.domains.robotics import PositionGoal,mujoco_identity,run_mujoco
                scene=MujocoScene(args.scene.read_text(),'slider',(0.0,),100,400)
                goal=PositionGoal('x',.25,.001)
                raw=mapping(output,runtime,{'type':'provided','options':{'identity':mujoco_identity(scene,goal=goal,max_tool_calls=3)}},['mujoco_control'])
                raw['workflow']['roles'][0]['system_prompt']='Use the supplied tool evidence. Never invent a tool result. Your final answer must be one JSON object with exactly the keys "x" and "unit": {"x": number, "unit": "m"}. Set x to the latest observed position_m[0]. Do not use position_m as a final key, add keys, or include prose or Markdown.'
                instruction='The scene is a bounded position-controlled slider. Move the selected body to x=0.25 metres (tolerance 0.001). Each tool call advances 100 steps. Use mujoco_control controls [0.25], observe position, and repeat that control if needed. You have at most 3 tool calls. Once within tolerance, return only the final JSON object {"x": number, "unit": "m"}; replace number with the actual latest observed position_m[0]. The exact required key is "x", not "position_m". Do not claim benchmark success.'
                invoke=lambda cfg:run_mujoco(cfg,task_id='robot',instruction=instruction,scene=scene,goal=goal,max_tool_calls=3,control=control)
            else:
                from alphaapollo.domains.math import solve_math
                from alphaapollo.task_service.control import TaskControl,action_digest,operation_views
                from alphaapollo.task_service.storage import atomic_json
                fixture=output/'workspace';fixture.mkdir();content=b'Solve 2*x+y=7 and x-y=2.';(fixture/'problem.txt').write_bytes(content)
                task=output/'task';task.mkdir();control=TaskControl(task,time.monotonic()+120)
                raw=mapping(output,runtime,{'type':'local_python','options':{'workspace_root':str(fixture),'files':{'problem.txt':hashlib.sha256(content).hexdigest()},'python_image':IMAGE,'max_tool_calls':1}},['run_python'])
                instruction='Solve 2*x+y=7 and x-y=2. Call run_python exactly once with the following exact approved source (no markdown inside the code argument). Do not alter the source. Then return only JSON with x and y as numbers and residuals as a two-number array from the observed result.\n```python\n'+MATH_CODE+'```'
                errors=decision_errors
                def approve():
                    try:
                        while time.monotonic()<control.deadline:
                            pending=[r for r in operation_views(task) if r['state']=='pending']
                            if pending:
                                assert len(pending)==1;r=pending[0];proposal=r['proposal']
                                from alphaapollo.common.execution.sandbox.approved_python import LIMITS
                                allowed=proposal.get('arguments')=={'code':MATH_CODE} and proposal.get('image_id')==IMAGE and proposal.get('scope')==LIMITS and r['id']==action_digest(proposal)
                                atomic_json(control.operations/(r['id']+'.decision.json'),{'id':r['id'],'decision':'allow' if allowed else 'deny'})
                                assert allowed,'Generated source did not match authorized exact program'
                                return
                            time.sleep(.01)
                        raise TimeoutError('exact-program proposal absent')
                    except BaseException as exc:errors.append(repr(exc));control.cancel()
                decision_thread=threading.Thread(target=approve);decision_thread.start()
                invoke=lambda cfg:solve_math(cfg,task_id='math',problem=instruction,control=control)
            config=parse_run_config(raw,base_dir=output);(output/'recipe.json').write_text(json.dumps(raw,indent=2));(output/'instruction.txt').write_text(instruction)
            started=time.monotonic();result=invoke(config);report['task_seconds']=time.monotonic()-started
            if decision_thread:decision_thread.join(5);assert not decision_thread.is_alive() and not errors,errors
            records=[json.loads(line) for line in (output/'run/trajectories.jsonl').read_text().splitlines()]
            results=result.workflows if args.profile=='robotics' else result
            assert len(results)==1 and results[0].status=='completed'
            from alphaapollo.reasoning.agents import AgentResult
            assert isinstance(results[0].output,AgentResult),type(results[0].output)
            report['workflow_status']=results[0].status
            final=results[0].output.final_text
            report['final_text']=final;report['model_request_count']=len(report['requests'])
            answer=json.loads(final);report['parsed_answer']=answer
            tool_returns=[v for v in walk(records) if v.get('call_id') and v.get('tool_id') and 'stdout' in v and 'exit_code' in v]
            report['tool_results']=tool_returns
            assert 1<=len(report['requests'])<=max_calls and tool_returns
            if args.profile=='math':
                ops=operation_views(task);assert len(ops)==1 and ops[0]['state']=='completed'
                observed=json.loads(ops[0]['result']['stdout']);assert observed=={'x':'3','y':'1','residuals':['0','0']}
                assert ops[0]['result']['container_removed'] is True
                assert answer=={'x':3,'y':1,'residuals':[0,0]}
                report['operations']=ops
            elif args.profile=='bio':
                payloads=[json.loads(v['stdout']) for v in tool_returns if v['tool_id']=='compound_profile' and v['exit_code']==0]
                assert payloads
                rows={row['candidate_id']:row for row in payloads[0]['rows']}
                assert rows['caffeine']['molecular_formula']=='C8H10N4O2'
                assert abs(rows['caffeine']['molecular_weight']-194.194)/194.194<=1e-4
                assert rows['unknown']['status']=='missing_structure' and rows['unknown']['molecular_weight'] is None
                assert set(answer)=={'formula','molecular_weight','unknown_status'}
                assert answer['formula']=='C8H10N4O2' and answer['unknown_status']=='missing_structure'
                assert type(answer['molecular_weight']) in (int,float) and abs(answer['molecular_weight']-194.194)/194.194<=1e-4
            else:
                observed=[asdict(row) for row in result.observations];report['numeric_observations']=observed
                report['goal_checks']=[asdict(row) for row in result.goal_checks]
                assert len(result.goal_checks)==len(observed) and result.goal_checks[-1].within_tolerance
                assert result.goal_checks[-1].target_m==.25 and result.goal_checks[-1].tolerance_m==.001
                assert all(row['success'] is None for row in observed)
                assert len(observed)-1<=3 and observed[-1]['episode_steps_used']<=300
                assert 2<=len(observed)<=4 and abs(observed[-1]['position_m'][0]-.25)<=.001
                assert observed[-1]['episode_steps_used']<=400 and observed[-1]['success'] is None
                assert set(answer)=={'x','unit'} and answer['unit']=='m' and type(answer['x']) in (int,float)
                assert abs(answer['x']-observed[-1]['position_m'][0])<=.001
        assert not control.cleanup_errors and not control.cleanup_unknown
        report['runtime_cleanup']={'errors':list(control.cleanup_errors),'unknown':list(control.cleanup_unknown)}
        assert report['task_seconds']<=120
        assert not FORBIDDEN.intersection(sys.modules)
        report['status']='passed'
    except BaseException as exc:
        report.update(status='failed',error_type=type(exc).__name__,error=str(exc));failure=exc
    finally:
        cleanup_errors=[]
        def clean(label, operation):
            try: operation()
            except BaseException as error: cleanup_errors.append({'stage':label,'error':repr(error)})
        if control is not None: clean('cancel',control.cancel)
        if decision_thread is not None:
            clean('decision join',lambda:decision_thread.join(5))
            if decision_thread.is_alive():cleanup_errors.append({'stage':'decision','error':'thread alive'})
        if proxy is not None:
            clean('proxy shutdown',proxy.shutdown);clean('proxy close',proxy.server_close)
        if proxy_thread is not None:
            clean('proxy join',lambda:proxy_thread.join(5))
            if proxy_thread.is_alive():cleanup_errors.append({'stage':'proxy','error':'thread alive'})
        if process is not None:
            def stop_server():
                if process.poll() is None:
                    os.killpg(process.pid,signal.SIGTERM)
                    try:process.wait(timeout=10)
                    except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=5)
                report['owned_server_returncode']=process.returncode
                report['owned_server_reaped']=process.poll() is not None
                with socket.socket() as check:
                    check.settimeout(1)
                    report['owned_listener_closed']=check.connect_ex(('127.0.0.1',port))!=0
                assert report['owned_server_reaped'] and report['owned_listener_closed']
                report['model_unchanged']=digest(args.model_file)==MODEL_SHA
                report['server_unchanged']=digest(args.server)==SERVER_SHA
                assert report['model_unchanged'] and report['server_unchanged']
            clean('owned server',stop_server)
        if before is not None:
            def verify_after():
                report['installed_after']=installed('installed-after')
                assert report['installed_after']==before
            clean('installed identity',verify_after)
        if cleanup_errors:
            report.update(status='failed',cleanup_errors=cleanup_errors)
        report['decision_errors']=decision_errors
        report['helper_sha256']=digest(__file__)
        save()
    print(json.dumps({'status':report['status'],'report':str(output/'report.json')}))
    if failure is not None:raise failure
    if report['status']!='passed':raise RuntimeError('acceptance did not pass')

if __name__=='__main__':main()
