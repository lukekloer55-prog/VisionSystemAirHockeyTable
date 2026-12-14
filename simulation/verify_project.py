"""Reproducible checks; passing software tests does not establish training convergence."""
import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import tomllib
import unittest

ROOT=Path(__file__).resolve().parent
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
INTEGRATION=[('table_demo.py','--check'),('plotclock_demo.py','--check'),
    ('check_training.py',),('check_joint_travel.py',),('check_mjx_proxy.py',),
    ('check_parallel.py',),('check_cpu_import.py',),('check_model_source.py',),
    ('check_gpu_panel.py',),('check_gpu_league.py',),('check_solo_training.py',),
    ('check_factorial_training.py',)]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--integration',action='store_true',help='Run isolated CPU training/save/import/league/factorial checks')
    parser.add_argument('--mjx-device',choices=['cpu','gpu'],help='Also run actual MJX movement/game/hybrid checks on this explicit device')
    parser.add_argument('--output',type=Path,default=Path('verification-report.json'))
    args=parser.parse_args();output=args.output.resolve();started=time.monotonic()
    report={'python':sys.version,'platform':sys.platform,'source':str(ROOT),'syntax':[],
            'unit':{},'integration':[],'mjx_device':args.mjx_device,
            'scope':'Software correctness checks; no guarantee of learning success or physical hardware readiness'}
    try:
        for p in sorted(ROOT.iterdir()):
            if not p.is_file() or p.suffix not in ('.py','.json','.toml'):continue
            item={'file':p.name,'passed':True}
            try:
                contents=p.read_text(encoding='utf-8-sig')
                if p.suffix=='.py':ast.parse(contents,filename=p.name)
                elif p.suffix=='.json':json.loads(contents)
                else:tomllib.loads(contents)
            except Exception as e:item.update(passed=False,error=str(e))
            report['syntax'].append(item)
        modules=[p.stem for p in sorted(ROOT.glob('check_*.py')) if 'unittest.TestCase' in p.read_text()]
        # Tests use process-local temporary folders. Keep generated data away from saved runs.
        with tempfile.TemporaryDirectory(prefix='airhockey-verification-') as temp:
            old_cwd=Path.cwd();os.chdir(temp)
            try:
                result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(modules))
                report['unit']={'modules':modules,'tests':result.testsRun,'passed':result.wasSuccessful(),
                    'failures':[{'test':str(t),'detail':d} for t,d in result.failures],
                    'errors':[{'test':str(t),'detail':d} for t,d in result.errors],
                    'skipped':[(str(t),r) for t,r in result.skipped]}
                checks=list(INTEGRATION) if args.integration else []
                if args.mjx_device:checks.extend((p,'--device',args.mjx_device) for p in ('check_mjx_training.py','check_gpu_game.py','check_hybrid.py'))
                for check in checks:
                    begin=time.monotonic()
                    try:
                        result=subprocess.run([sys.executable,str(ROOT/check[0]),*check[1:]],cwd=temp,
                            capture_output=True,text=True,timeout=900)
                        row={'command':list(check),'passed':result.returncode==0,'exit_code':result.returncode,
                             'output':result.stdout+result.stderr}
                    except subprocess.TimeoutExpired as e:
                        row={'command':list(check),'passed':False,'error':'Timed out after 900 seconds'}
                    row['seconds']=time.monotonic()-begin;report['integration'].append(row)
                    print(('PASS ' if row['passed'] else 'FAIL ')+' '.join(check),flush=True)
            finally:os.chdir(old_cwd)
        report['passed']=all(r['passed'] for r in report['syntax']) and report['unit'].get('passed',False) and all(r['passed'] for r in report['integration'])
    except Exception as e:
        report.update(passed=False,error=f'{type(e).__name__}: {e}')
    finally:
        report['seconds']=time.monotonic()-started
        output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2),encoding='utf-8')
        print('Report:',output,flush=True)
    return 0 if report.get('passed') else 1

if __name__=='__main__':raise SystemExit(main())
