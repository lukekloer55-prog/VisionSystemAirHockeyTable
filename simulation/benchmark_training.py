"""Compare full training throughput, including CPU rewards and PPO, in isolated processes.
Does not load or modify saved runs. Stop other training before benchmarking.
"""
import argparse,json,os,subprocess,sys,time,tempfile
from pathlib import Path
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu-counts',type=int,nargs='+',default=[64,128,256])
    p.add_argument('--cpu-counts',type=int,nargs='+',default=[0,4])
    p.add_argument('--mode',choices=['movement','game'],default='movement')
    p.add_argument('--output',type=Path,default=Path('training-benchmark.json'))
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if any(not 1<=n<=256 for n in a.gpu_counts) or any(not 0<=n<=min(32,os.cpu_count() or 1) for n in a.cpu_counts):p.error('GPU 1..256; CPU 0..available cores, max 32')
    if a.worker:
        import torch
        torch.set_num_threads(1)
        from stable_baselines3 import PPO
        from mjx_movement import MJXMovement
        from hybrid_movement import HybridMovement
        from skills_env import Curriculum
        from airhockey_env import Settings
        from servo_profile import nameplate
        settings=nameplate(Settings());settings.action_angle_rad=3.141592653589793
        curr=Curriculum();env=None;gpu=None
        try:
            gpu=MJXMovement(a.gpu_counts[0],'gpu',1,settings,mode=a.mode)
            env=HybridMovement(gpu,a.cpu_counts[0],settings,curr,1) if a.cpu_counts[0] else gpu
            model=PPO('MlpPolicy',env,device='cpu',n_steps=256,batch_size=64,n_epochs=5,seed=1,policy_kwargs={'net_arch':[64,64]})
            batch=256*env.num_envs
            print('Warm-up: compilation and one full PPO update',flush=True)
            model.learn(batch)
            start=time.perf_counter();before=model.num_timesteps
            model.learn(2*batch,reset_num_timesteps=False)
            elapsed=time.perf_counter()-start
            result={'gpu_worlds':a.gpu_counts[0],'cpu_worlds':a.cpu_counts[0],'steps_per_second':(model.num_timesteps-before)/elapsed,'seconds':elapsed,'mode':a.mode}
            a.output.write_text(json.dumps(result));print(result,flush=True)
        finally:
            if env is not None:env.close()
            elif gpu is not None:gpu.close()
        return
    rows=[]
    with tempfile.TemporaryDirectory(prefix='airhockey-bench-') as folder:
        for g in a.gpu_counts:
            for c in a.cpu_counts:
                result=Path(folder)/'result.json'
                if result.exists():result.unlink()
                print(f'Benchmarking {g} GPU + {c} CPU worlds; compilation can take minutes',flush=True)
                proc=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker','--gpu-counts',str(g),'--cpu-counts',str(c),'--mode',a.mode,'--output',str(result)])
                rows.append(json.loads(result.read_text()) if proc.returncode==0 and result.exists() else {'gpu_worlds':g,'cpu_worlds':c,'error':'Benchmark failed; see output above'})
                a.output.write_text(json.dumps(rows,indent=2))
    valid=[x for x in rows if 'steps_per_second' in x]
    if valid:print('Fastest measured configuration:',max(valid,key=lambda x:x['steps_per_second']))
    else:raise SystemExit('No successful measurements')
if __name__=='__main__':main()
