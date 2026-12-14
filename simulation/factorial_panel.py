"""Local panel adapter for bounded, sequential factorial studies."""
import json,os,shutil,subprocess,sys
from pathlib import Path
from factorial_training import create,validate,DEFAULT_FACTORS
from latest_model import remember

def path(c,name):
 study=c.root/'experiments'/c.path(name).name
 if study.resolve().parent!=(c.root/'experiments').resolve() or (c.root/'experiments').is_symlink():raise ValueError('Study must be inside the experiments folder')
 return study

def read(p,default):
 try:
  value=json.loads(p.read_text())
  return value if not isinstance(default,dict) or isinstance(value,dict) else default
 except (OSError,ValueError):return default

def tail(p):
 try:
  with p.open('rb') as f:f.seek(max(0,p.stat().st_size-12000));return f.read().decode('utf-8',errors='replace')
 except OSError:return ''

def state(c):
 rows=[]
 for p in sorted((c.root/'experiments').glob('*/study.json')):
  study=p.parent;m=read(p,{})
  rows.append({'name':study.name,'config':m.get('config',{}),'running':c.running(study),'progress':read(study/'progress.json',{}),'log':tail(study/'study.log'),'report':read(study/'report.json',{}),'jobs':[{**j,'result':read(study/j['id']/'result.json',{})} for j in m.get('jobs',[]) if (study/j['id']/'result.json').exists()]})
 return {'studies':rows,'defaults':validate({}),'factors':DEFAULT_FACTORS}

def action(c,action,data):
 with c.lock:
  study=path(c,data.get('name',''))
  if action=='stop':
   if not (study/'study.json').exists():raise ValueError('Study not found')
   (study/'STOP').touch();return {'ok':True}
  if action=='promote':
   m=read(study/'study.json',{});job=next((j for j in m.get('jobs',[]) if j['id']==data.get('job')),None)
   if not job or not (study/job['id']/'result.json').exists():raise ValueError('Choose a completed job')
   source=study/job['id'];name=(study.name[:55]+'-'+job['id']);dest=c.path(name)
   if dest.exists():raise ValueError('This model is already copied to training runs')
   from train_skills import Store
   dest.mkdir()
   try:c.copy_snapshot(source,dest)
   except Exception:
    shutil.rmtree(dest);raise
   remember(c.root,name)
   return {'ok':True,'name':name}
  if action!='start':raise ValueError('Unknown experiment action')
  if c.process is not None and c.process.poll() is None:raise ValueError('Stop existing training or experiment before starting another')
  if c.running(study):raise ValueError('Study is already running')
  if any(c.running(p) for p in c.root.iterdir() if p.is_dir()):raise ValueError('Stop the active trainer first')
  if not (study/'study.json').exists():create(study,c.path(data.get('source','')),data.get('config',{}))
  config=read(study/'study.json',{})['config']
  python=c.code/'.venv-mjx'/('Scripts/python.exe' if os.name=='nt' else 'bin/python') if config['backend']=='gpu' else Path(sys.executable)
  if not python.is_file():raise ValueError('Install .venv-mjx for GPU studies first')
  with (study/'study.log').open('a',encoding='utf-8') as log:
   c.process=subprocess.Popen([str(python),str(c.code/'factorial_training.py'),'--study',str(study)],cwd=c.code,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
  c.owned_run=study
  return {'ok':True}
