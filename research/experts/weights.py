import os,json,torch
from pathlib import Path
import torch.nn.functional as F
from safetensors import safe_open
from metrics import measure
from moelab_grouped.kernels import execute,route
torch.manual_seed(5090)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=True
root=Path(os.environ['OLMOE'])
cfg=json.load(open(root/'config.json'))
assert (cfg['hidden_size'],cfg['intermediate_size'],cfg['num_experts'],cfg['num_experts_per_tok'],
    cfg['norm_topk_prob'],cfg['hidden_act'],cfg['num_hidden_layers'])==(2048,1024,64,8,False,'silu',16)
index=json.load(open(root/'model.safetensors.index.json'))['weight_map']
def weights(layer):
    def get(name):
        key=f'model.layers.{layer}.mlp.'+name+'.weight'
        with safe_open(root/index[key],framework='pt',device='cpu') as f:return f.get_tensor(key)
    def stack(part):return torch.stack([get(f'experts.{i}.{part}_proj') for i in range(64)]).cuda()
    return get('gate').cuda(),torch.cat([stack('gate'),stack('up')],1),stack('down')

