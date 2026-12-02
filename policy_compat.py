"""Extend obs24 policies to obs36 without changing their initial actions.

The twelve tactical input columns start at zero. Adam state is reset only during
this one-time migration; network weights, timestep count and hyperparameters stay.
"""
import io
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO as BasePPO
from stable_baselines3.common.save_util import load_from_zip_file, save_to_zip_file

class PPO(BasePPO):
    @classmethod
    def load(cls,path,env=None,device='auto',**kwargs):
        data,params,variables=load_from_zip_file(path,device=device)
        if data['observation_space'].shape!=(24,):
            return super().load(path,env=env,device=device,**kwargs)
        data['observation_space']=spaces.Box(-np.inf,np.inf,(36,),np.float32)
        data['_last_obs']=None;data['_last_original_obs']=None
        changed=0
        for key in ('mlp_extractor.policy_net.0.weight','mlp_extractor.value_net.0.weight'):
            old=params['policy'][key]
            if old.shape[1]!=24:raise ValueError('Unsupported legacy policy input architecture')
            params['policy'][key]=torch.cat([old,torch.zeros((old.shape[0],12),device=old.device,dtype=old.dtype)],dim=1);changed+=1
        params['policy.optimizer']['state']={}
        buffer=io.BytesIO();save_to_zip_file(buffer,data,params,variables);buffer.seek(0)
        print('Migrated obs24 checkpoint to obs36: preserved weights, zero-initialized tactical inputs; reset optimizer moments.',flush=True)
        return super().load(buffer,env=env,device=device,**kwargs)
