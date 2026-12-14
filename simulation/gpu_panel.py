"""GPU movement dashboard helpers; shares process ownership with CPU panel."""
from latest_model import remember,preferred
import json,os,subprocess,threading,io,zipfile,sys
from pathlib import Path
from dataclasses import asdict
from skills_env import Curriculum
from skills_controls import validate,atomic_json,controls

def state(c):
    runs=[]
    for path in c.root.iterdir():
        if not path.is_dir() or path.is_symlink() or not (path/'mjx_run.json').exists():continue
        try:
            c.path(path.name)
            row={'name':path.name,'running':c.running(path),'checkpoint':(path/'latest.zip').exists()}
            row.update(json.loads((path/'mjx_run.json').read_text()))
            if (path/'progress.json').exists():row.update(json.loads((path/'progress.json').read_text()))
            log=path.with_name(path.name+'.trainer.log')
            if log.exists():
                with log.open('rb') as f:
                    f.seek(max(0,log.stat().st_size-10000));row['log']=f.read().decode(errors='replace')
            if (path/'service.json').exists() and row['running']:
                unit=json.loads((path/'service.json').read_text()).get('unit')
                if unit in ('airhockey-movement.service','airhockey-selfplay.service','airhockey-league.service'):
                    try:
                        journal=subprocess.run(['journalctl','--user','-u',unit,'-n','60','--no-pager','-o','cat'],capture_output=True,text=True,timeout=2)
                        if journal.returncode==0:row['log']=journal.stdout
                    except (OSError,subprocess.TimeoutExpired):pass
            if c.owned_run==path and c.process is not None and not row['running']:row['exit_code']=c.process.poll()
            if (path/'league_game.json').exists():row['league_game']=json.loads((path/'league_game.json').read_text())
            from episode_diagnostics import summary
            row['diagnostics']=summary(path)
            runs.append(row)
        except (ValueError,OSError):continue
    pending=getattr(c,'gpu_launch',None)
    if pending and not any(r['name']==pending['name'] for r in runs):
        row={**pending,'checkpoint':False,'running':c.process is not None and c.process.poll() is None,'exit_code':c.process.poll() if c.process else None}
        log=c.root/(pending['name']+'.trainer.log')
        if log.exists():
            with log.open('rb') as f:
                f.seek(max(0,log.stat().st_size-10000));row['log']=f.read().decode(errors='replace')
        runs.append(row)
    sources=[]
    for row in c.state()['runs']:
        if row.get('checkpoint'):sources.append({'name':row['name'],'label':'CPU: '+row.get('display_name',row['name']),'curriculum':row.get('curriculum',{})})
    sources += [{'name':r['name'],'label':'GPU/hybrid: '+r['name'],'curriculum':r.get('curriculum',{})} for r in runs if r.get('checkpoint')]
    return {'default_source':preferred(c.root,sources),'sources':sources,'cpu_count':min(32,os.cpu_count() or 1),'runs':runs,'controls':controls('movement'),'controls_by_mode':{m:controls(m) for m in ('movement','selfplay','league')},'defaults':asdict(Curriculum())}

def action(c,kind,data):
    with c.lock:
        path=c.path(data['name'])
        if (path/'progression.json').exists():raise ValueError('Use the Automatic training progression page for this run')
        if kind=='start':
            if (c.process is not None and c.process.poll() is None) or any(c.running(p) for p in c.root.iterdir() if p.is_dir()):raise ValueError('Stop and save the active trainer first')
            count=data.get('num_envs',64)
            if type(count)!=int or not 1<=count<=256:raise ValueError('Use 1..256 simulations')
            python=c.code/'.venv-mjx'/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
            if not python.exists():raise ValueError('Install .venv-mjx and requirements-mjx-training.txt first')
            cpu=data.get('cpu_envs',0)
            if type(cpu)!=int or not 0<=cpu<=min(32,os.cpu_count() or 1):raise ValueError('CPU simulations must fit available cores (max 32)')
            mode=data.get('mode','movement')
            if data.get('resume') and (path/'mjx_run.json').exists():mode=json.loads((path/'mjx_run.json').read_text()).get('mode','movement')
            if mode not in ('movement','selfplay','league'):raise ValueError('Unknown training mode')
            script='train_mjx_movement.py' if mode=='movement' else 'train_gpu_league.py'
            args=[str(python),'-u',str(c.code/script),'--run-dir',str(path),'--num-envs',str(count),'--cpu-envs',str(cpu)]
            if mode!='movement':args+=['--mode',mode]
            if data.get('resume'):
                if not (path/'mjx_run.json').exists() or not (path/'latest.zip').exists():raise ValueError('No saved GPU checkpoint to resume')
                args+=['--resume']
            else:
                if path.exists():raise ValueError('Name already exists; select Resume or use a new name')
                values=validate(mode,data['values']);config=c.root/'.ui-configs'/(path.name+'.mjx.json')
                config.parent.mkdir(exist_ok=True);atomic_json(config,{**asdict(Curriculum()),**values})
                args+=['--curriculum',str(config)]
                if data.get('fast_servo',True) and not data.get('initial_run'):args+=['--servo-profile','nameplate']
                if mode=='movement' and data.get('expand_joint_travel',True) and not data.get('initial_run'):args+=['--expand-joint-travel']
                if data.get('initial_run'):
                    source=c.path(data['initial_run'])
                    if c.running(source):raise ValueError('Stop and save the source run before copying it')
                    from model_source import load_source
                    from transfer_profile import inherit_arm
                    saved,_=load_source(source)
                    atomic_json(config,asdict(inherit_arm(Curriculum(**{**asdict(Curriculum()),**values}),saved)))
                    args+=['--initial-run',str(source)]
            opts={'cwd':str(c.code),'stdin':subprocess.DEVNULL,'stdout':subprocess.PIPE,'stderr':subprocess.STDOUT}
            if os.name=='nt':opts['creationflags']=subprocess.CREATE_NO_WINDOW
            c.process=subprocess.Popen(args,**opts);c.owned_run=path;c.gpu_launch={'name':path.name,'mode':mode,'num_envs':count,'cpu_envs':cpu,'total_envs':count+cpu,'phase':'starting'}
            remember(c.root,path.name)
            c.log_thread=threading.Thread(target=c._logs,args=(c.process,path),daemon=True);c.log_thread.start()
            return {'message':'Starting GPU/hybrid training. Compilation can take minutes; training continues until Stop & save.'}
        if not (path/'mjx_run.json').exists():raise ValueError('Select a GPU run')
        if kind in ('watch','replay'):
            if kind=='replay' and not (path/'latest.zip').exists():raise ValueError('Save a checkpoint first')
            if kind=='watch' and not c.running(path):raise ValueError('Start training for live view, or use Replay saved model')
            c.viewers=[v for v in c.viewers if v.poll() is None]
            if c.viewers:raise ValueError('Close the existing viewer windows first')
            python=c.code/'.venv-mjx'/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
            command=[str(python),str(c.code/'watch_hybrid.py'),'--run-dir',str(path)]
            if kind=='watch':command+=['--live']
            opts={'cwd':str(c.code),'stdin':subprocess.DEVNULL}
            if os.name=='nt':opts['creationflags']=subprocess.CREATE_NO_WINDOW
            c.viewers.append(subprocess.Popen(command,**opts))
            return {'message':'Opening native simulation viewer windows on the training PC. Close them to disable live sampling.'}
        if kind in ('stop','save'):
            if c.running(path):(path/('STOP' if kind=='stop' else 'SAVE')).touch()
            return {'message':'Requested '+kind+'. Wait for the next training boundary.'}
        if kind=='rewards':
            mode=json.loads((path/'mjx_run.json').read_text()).get('mode','movement')
            values=validate(mode,data['values'])
            saved=json.loads((path/'mjx_run.json').read_text()).get('curriculum',{})
            if bool(saved.get('game_drill',0))!=bool(values.get('game_drill',0)):raise ValueError('Create a new run from this model to switch between solo drills and full play')
            atomic_json(path/'pending_rewards.json',{'values':values})
            return {'message':'Rewards queued for the next rollout, or resume.'}
        raise ValueError('Unknown GPU action')

def export(c,name):
    path=c.path(name)
    if not (path/'mjx_run.json').exists() or not (path/'latest.zip').exists():raise ValueError('No saved GPU checkpoint yet')
    if (path/'CURRENT.json').exists():
        # CPU and GPU now share the committed snapshot format. Build all legacy
        # aliases from that captured generation, not mutable live sidecars.
        b=io.BytesIO(c.export(name))
        with zipfile.ZipFile(b,'a',zipfile.ZIP_DEFLATED) as z:
            pointer=json.loads(z.read(name+'/CURRENT.json'));base=name+'/'+pointer['snapshot']+'/'
            state=json.loads(z.read(base+'state.json'))
            z.writestr(name+'/latest.zip',z.read(base+'champion.zip'))
            z.writestr(name+'/mjx_run.json',json.dumps(state))
            z.writestr(name+'/curriculum.json',json.dumps(state.get('curriculum',{})))
            z.writestr(name+'/progress.json',json.dumps({'total_steps':state.get('total_steps',0)}))
        return b.getvalue()
    if c.running(path):raise ValueError('Stop and save this older GPU run before exporting, so its model and settings stay together')
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ('latest.zip','mjx_run.json','progress.json','curriculum.json','league_game.json'):
            p=path/name
            if p.exists():z.write(p,path.name+'/'+name)
    return b.getvalue()
