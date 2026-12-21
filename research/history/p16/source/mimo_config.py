from transformers import AutoConfig,Qwen2Config
from pathlib import Path
from safetensors import safe_open
import json,torch
root=Path('../models/mimo')
class LocalMiMoConfig(Qwen2Config):
    model_type='mimo'
def register():
    AutoConfig.register('mimo',LocalMiMoConfig,exist_ok=True)
    raw=json.loads((root/'config.json').read_text())
    cfg=AutoConfig.from_pretrained(root,trust_remote_code=False)
    for k,v in raw.items():
        if k not in ('torch_dtype','sliding_window','transformers_version'):
            assert getattr(cfg,k)==v,k
    assert not cfg.use_sliding_window and cfg.num_nextn_predict_layers==1
def verify(r):
    m=r.drafter.model
    print('DRAFTER',type(m).__name__,flush=True)
    p=dict(m.named_parameters())
    print([k for k in p if 'mtp' in k],flush=True)
    with safe_open(root/'model-00004-of-00004.safetensors',framework='pt') as f:
        for k in f.keys():
            if 'mtp_layers' not in k:continue
            name=m.map_model_name_to_mtp_param_name(k)
            j=None
            for part,fused,index in [('q_proj','qkv_proj',0),('k_proj','qkv_proj',1),('v_proj','qkv_proj',2),('gate_proj','gate_up_proj',0),('up_proj','gate_up_proj',1)]:
                if part in name:
                    j=index
                    name=name.replace(part,fused)
                    break
            x=p[name].detach().cpu()
            y=f.get_tensor(k)
            if j is not None:
                pos=([0,4096,5120] if 'qkv_proj' in name else [0,11008])[j]
                x=x[pos:pos+len(y)]
            assert torch.equal(x,y.to(x.dtype)),k
            print('MATCH',k,tuple(y.shape),flush=True)
if __name__=='__main__':register()
