"""Local-only dashboard adapter for automatic curriculum runs."""
import json,os,subprocess,sys,threading
from pathlib import Path
from progression import DEFAULTS,validate_config,plan
from factorial_panel import read,tail

def state(c):
    rows=[];errors=[]
    for manifest in sorted(c.root.glob('*/progression.json')):
        p=manifest.parent
        if p.is_symlink():continue
        try:
            c.path(p.name)
            saved=read(manifest,{})
            if not isinstance(saved.get('config'),dict):raise ValueError('Missing or invalid configuration')
            config=validate_config(saved['config'])
        except (ValueError,KeyError,TypeError) as error:
            # One interrupted/corrupt manifest must not hide every healthy run.
            errors.append(f'{p.name}: cannot read progression manifest ({error})')
            continue
        row={'name':p.name,'config':config,'running':c.running(p),
             'checkpoint':(p/'CURRENT.json').exists(),'status':read(p/'progression_status.json',{}),
             'supervisor':read(p/'supervisor_status.json',{}),
             'log':tail(p/'worker.log') if (p/'worker.log').exists() else tail(p.with_name(p.name+'.trainer.log')),'selfplay_log':tail(p/'selfplay.log')}
        if c.owned_run==p and c.process is not None:row['exit_code']=c.process.poll()
        rows.append(row)
    return {'runs':rows,'defaults':DEFAULTS,'stages':plan(),'errors':errors}

def action(c,kind,data):
    with c.lock:
        run=c.path(data.get('name',''))
        if len(run.name)>65:raise ValueError('Progression names must be at most 65 characters (space reserved for self-play)')
        if kind in ('stop','save'):
            if not (run/'progression.json').exists():raise ValueError('Progression run not found')
            (run/('STOP' if kind=='stop' else 'SAVE')).touch()
            child=c.path(read(run/'progression_status.json',{}).get('selfplay_run',run.name+'-selfplay'))
            if (child/'CURRENT.json').exists():
                (child/('STOP' if kind=='stop' else 'SAVE')).touch()
            return {'message':'Stop/save requested. Wait for the trainer to finish saving.'}
        if kind=='example':
            c.viewers=[p for p in c.viewers if p.poll() is None]
            if c.viewers:raise ValueError('Close the existing viewer before opening another')
            files=sorted(p for p in (run/'demonstrations').glob('*.npz') if not p.is_symlink())
            if not files:raise ValueError('No verified successful demonstration has been saved yet')
            status=read(run/'progression_status.json',{})
            preferred=Path((status.get('demonstration_report') or {}).get('archive') or '').name
            path=next((p for p in files if p.name==preferred),max(files,key=lambda p:p.stat().st_mtime))
            process=subprocess.Popen([sys.executable,str(c.code/'replay_skill_example.py'),'--archive',str(path)],cwd=c.code,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            c.viewers.append(process)
            return {'message':'Opening a recorded successful demonstration. This is the teacher example, not the current learned policy.'}
        if kind=='replay':
            if not (run/'CURRENT.json').exists():raise ValueError('Wait for the first checkpoint')
            c.viewers=[p for p in c.viewers if p.poll() is None]
            if c.viewers:raise ValueError('Close the existing viewer before opening another')
            # Freeze the selected stage for this viewer; its MuJoCo model cannot change shape mid-run.
            import tempfile,shutil
            folder=Path(tempfile.mkdtemp(prefix='airhockey-replay-'))
            try:
                c.copy_snapshot(run,folder)
                options={'cwd':c.code,'creationflags':subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0}
                process=subprocess.Popen([sys.executable,str(c.code/'watch_skills.py'),'--run-dir',str(folder)],**options)
            except Exception:
                shutil.rmtree(folder);raise
            c.viewers.append(process)
            def cleanup():
                process.wait();shutil.rmtree(folder,ignore_errors=True)
            threading.Thread(target=cleanup,daemon=True).start()
            return {'message':'Opening a frozen checkpoint replay on this PC. Close and reopen to see later progress.'}
        if kind!='start':raise ValueError('Unknown progression action')
        if c.process is not None and c.process.poll() is None or any(c.running(p) for p in c.root.iterdir() if p.is_dir()):raise ValueError('Stop the active trainer first')
        resume=data.get('resume',False)
        if type(resume) is not bool:raise ValueError('resume must be boolean')
        if resume:
            if not (run/'progression.json').exists() or not (run/'CURRENT.json').exists():raise ValueError('No saved progression checkpoint')
            config=validate_config(read(run/'progression.json',{})['config'])
        else:
            if run.exists() or run.with_name(run.name+'-selfplay').exists():raise ValueError('Choose a new name; this name or its self-play run already exists')
            config=validate_config(data.get('config',{}))
        if config['cpu_worlds']>min(32,os.cpu_count() or 1) or config['backend']=='cpu' and config['worlds']>min(32,os.cpu_count() or 1):raise ValueError('CPU world count exceeds available cores')
        python=c.code/'.venv-mjx'/('Scripts/python.exe' if os.name=='nt' else 'bin/python') if config['backend']=='gpu' else Path(sys.executable)
        if not python.is_file():raise ValueError('Install the GPU training environment first, or choose CPU')
        args=[str(python),'-u',str(c.code/'progression_supervisor.py'),'--run-dir',str(run)]
        if not resume:
            from skills_controls import atomic_json
            path=c.root/'.ui-configs'/(run.name+'.progression.json');path.parent.mkdir(exist_ok=True)
            atomic_json(path,config);args+=['--config',str(path)]
        else:(run/'STOP').unlink(missing_ok=True)
        c.process=subprocess.Popen(args,cwd=c.code,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        c.owned_run=run;c.log_thread=threading.Thread(target=c._logs,args=(c.process,run),daemon=True);c.log_thread.start()
        return {'message':'Progression starting. Browser may close; keep the server and PC running. Compilation may take minutes.'}
