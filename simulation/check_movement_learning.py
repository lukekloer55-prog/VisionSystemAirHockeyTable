"""Optional real CPU learning benchmark; creates a fresh policy, never edits a run."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from policy_compat import PPO
from airhockey_env import Settings
from servo_profile import nameplate
from progression import curriculum,quality,gates
from train_progression import cpu_world,evaluate,compact,apply_learning_rate
from movement_demonstrations import fit_movement

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('movement-learning-report.json'))
    args=parser.parse_args();torch.set_num_threads(1)
    if args.output.exists():parser.error('Choose a new output filename; existing evidence will not be overwritten')
    settings=nameplate(Settings());settings.action_angle_rad=np.pi
    env=cpu_world('movement',settings,curriculum(0));started=time.monotonic()
    def score(model):
        r=compact(evaluate(model,settings,0,32,6000000,lambda:False));return quality(r),r
    def progress(**kw):
        if 'demonstration_results' in kw:print(json.dumps(kw),flush=True)
    try:
        policy=PPO('MlpPolicy',env,n_steps=128,batch_size=64,n_epochs=5,seed=42,
                   policy_kwargs={'net_arch':[64,64]},device='cpu')
        policy,teaching=fit_movement(policy,env,100042,lambda:False,progress,score)
        results={'teaching':teaching,'held_out':[],'ppo':[]}
        for seed in (8000000,12000000):
            r=compact(evaluate(policy,settings,0,64,seed,lambda:False));results['held_out'].append(r);print('HELD_OUT',json.dumps(r),flush=True)
        policy.set_env(env);apply_learning_rate(policy,3e-5);policy.ent_coef=0.;policy.target_kl=.02
        for block in range(3):
            policy.learn(8192,reset_num_timesteps=False)
            r=compact(evaluate(policy,settings,0,32,13000000,lambda:False));results['ppo'].append(r);print('AFTER_PPO',json.dumps(r),flush=True)
        results['seconds']=time.monotonic()-started
        results['final_gate_reasons']=gates(0,results['ppo'][-1])
        args.output.write_text(json.dumps(results,indent=2),encoding='utf-8')
        if results['final_gate_reasons']:raise SystemExit('Learning benchmark did not pass: '+str(results['final_gate_reasons']))
    finally:env.close()

if __name__=='__main__':main()
