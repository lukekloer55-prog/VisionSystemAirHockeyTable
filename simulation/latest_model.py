"""Remember the last launched training run, selecting only usable checkpoints."""
import json,time
from pathlib import Path
from skills_controls import atomic_json

def remember(root,name):
    atomic_json(Path(root)/'.latest-training.json',{'name':name,'revision':time.time_ns()})

def preferred(root,sources):
    root=Path(root);names={row['name'] for row in sources}
    try:
        choice=json.loads((root/'.latest-training.json').read_text())
        if choice.get('name') in names:return choice
    except (OSError,ValueError,TypeError,AttributeError):pass
    # First install, deleted run or launch without a checkpoint: keep a usable source.
    def updated(name):
        try:return max((p.stat().st_mtime_ns for p in (root/name/'CURRENT.json',root/name/'latest.zip') if p.exists()),default=0)
        except OSError:return 0
    name=max(names,key=lambda n:(updated(n),n)) if names else ''
    return {'name':name,'revision':0}
