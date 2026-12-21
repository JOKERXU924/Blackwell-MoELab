import torch,transformers,sys,time,json,numpy as np,csv
from transformers import Qwen3Config,Qwen3ForCausalLM
from pathlib import Path
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
cfg=Qwen3Config(vocab_size=151936,hidden_size=1024,intermediate_size=3072,num_hidden_layers=28,num_attention_heads=16,num_key_value_heads=8,head_dim=128,rms_norm_eps=1e-6,rope_theta=1000000.,max_position_embeddings=40960,tie_word_embeddings=True,attention_bias=False,use_sliding_window=False)
cfg._attn_implementation='eager'
print(transformers.__version__,cfg)
with torch.device('cuda'):
 model=Qwen3ForCausalLM(cfg).float().eval()
state=model.state_dict()
M=json.load(open('cuda/manifest.json'))
assert set(state)==set(M['tensors'])|set(M['aliases'])
with torch.inference_mode():
 for k,v in M['tensors'].items():
  a=np.memmap(sys.argv[1],dtype='<f4',mode='c',offset=v['offset'],shape=tuple(v['shape']))
  state[k].copy_(torch.from_numpy(a))
 assert model.lm_head.weight.data_ptr()==model.model.embed_tokens.weight.data_ptr()
 torch.cuda.synchronize()
 with open('raw/tf.csv','w') as f:
  w=csv.writer(f);w.writerow(['path','round','length','sample','step','ms','token'])
  for rnd in range(4):
   for n in (32,128,512):
    x=[100+(733*j+17)%10000 for j in range(n+8)]
    for rep in range(-1,3 if rnd else 1):
     kv=None
     for j in range(9):
      a=x[:n] if not j else [x[n+j-1]]
      t=time.perf_counter_ns()
      res=model(input_ids=torch.tensor([a],device='cuda'),past_key_values=kv,use_cache=True,logits_to_keep=1)
      kv=res.past_key_values
      logits=res.logits[0,-1].cpu().numpy()
      tok=int(logits.argmax())
      ms=(time.perf_counter_ns()-t)/1e6
      assert kv.get_seq_length()==n+j and np.isfinite(logits).all()
      if rep>=0:w.writerow(['tf',rnd,n,rep,j,ms,tok])
      if not rnd and not rep:
       with open(f'raw/tf{n}.bin','ab') as out:out.write(logits.tobytes())
    f.flush()
 print(torch.cuda.max_memory_allocated())
