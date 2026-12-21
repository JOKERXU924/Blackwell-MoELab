from vllm.distributed.kv_transfer.kv_connector.v1.nixl_connector import NixlConnector
from lease import *
import torch
role=os.environ['ROLE']
def log(event,key='',**data):
 with open('raw/'+role+'.jsonl','a') as f:
  f.write(json.dumps(dict(t=time.monotonic_ns(),pid=os.getpid(),event=event,key=key,**data),default=str)+'\n')

class Agent:
 def __init__(self,a,w):
  self.a,self.w,self.active=a,w,{}
 def __getattr__(self,k):return getattr(self.a,k)
 def make_prepped_xfer(self,op,lh,local,rh,remote,notif_msg):
  h=self.a.make_prepped_xfer(op,lh,local,rh,remote,notif_msg=notif_msg)
  k=notif_msg.decode().rsplit(':',1)[0]
  assert op=='READ' and len(local)==len(remote)>0 and len(set(self.w.block_len_per_layer))==1
  self.active[id(h)]=[k,dict(descriptors=len(local),bytes=len(local)*self.w.get_backend_aware_kv_block_len(0),backend=str(self.a.query_xfer_backend(h)))]
  return h
 def transfer(self,h):
  k,d=self.active[id(h)]
  log('submit',k,**d)
  d['start']=time.monotonic_ns()
  return self.a.transfer(h)
 def check_xfer_state(self,h):
  s=self.a.check_xfer_state(h)
  if s=='DONE':
   k,d=self.active.pop(id(h))
   d['elapsed_us']=(time.monotonic_ns()-d['start'])/1000
   log('DONE',k,**d)
   save(path(k,'done'),d)
  return s
 def get_new_notifs(self):
  out=self.a.get_new_notifs()
  for ns in out.values():
   for n in ns:log('notification',n.decode().rsplit(':',1)[0])
  return out

def capture(mod,args,out):
 if type(mod).__name__=='LogitsProcessor' and out is not None:
  marker=root/(role+'.capture')
  if marker.exists():
   torch.save(out.detach().cpu(),root/(marker.read_text()+str(time.monotonic_ns())+'.pt'))

class LabNixl(NixlConnector):
 def update_state_after_alloc(self,request,blocks,num_external_tokens):
  if role=='P' and (request.kv_transfer_params or {}).get('do_remote_decode'):
   if not hasattr(self,'pending_host'):self.pending_host={}
   self.pending_host[request.request_id]=list(blocks.get_block_ids()[0])
  return super().update_state_after_alloc(request,blocks,num_external_tokens)
 def register_kv_caches(self,kv_caches):
  import vllm
  assert vllm.__version__=='0.11.0' and len(kv_caches)==16
  w=self.connector_worker
  assert w.device_type=='cuda' and w.tp_rank==0
  w.use_host_buffer=True
  w.kv_buffer_device='cpu'
  w.nixl_memory_type='DRAM'
  def allocate(kv_caches):
   w.host_xfer_buffers={}
   for name,t in kv_caches.items():
    assert t.shape==(2,256,16,16,128) and t.dtype==torch.bfloat16
    h=torch.empty_strided(t.size(),t.stride(),dtype=t.dtype,device='cpu',pin_memory=True)
    assert h.is_pinned() and t.stride(1)==32768
    w.host_xfer_buffers[name]=h
  w.initialize_host_xfer_buffer=allocate
  def move(k,ids,send):
   t0=time.monotonic_ns()
   ids=sorted(ids)
   assert ids and 0<=ids[0] and ids[-1]<256 and len(set(ids))==len(ids)
   spans=[]
   for b in ids:
    if spans and spans[-1][1]==b:spans[-1][1]+=1
    else:spans.append([b,b+1])
   for name,x in w.device_kv_caches.items():
    h=w.host_xfer_buffers[name]
    dest,src=(h,x) if send else (x,h)
    for l,r in spans:
     for plane in range(2):
      dest[plane,l:r].copy_(src[plane,l:r],non_blocking=True)
   torch.cuda.current_stream().synchronize()
   log('d2h' if send else 'h2d',k,blocks=ids,elapsed_us=(time.monotonic_ns()-t0)/1000)
  def save_blocks(metadata):
   for k,m in metadata.reqs_to_save.items():move(k,m,True)
  w.save_kv_to_host=save_blocks
  w.sync_recved_kv_to_device=lambda k,m:move(k,m.local_block_ids,False)
  w.copy_blocks=move
  super().register_kv_caches(kv_caches)
  w=self.connector_worker
  w.nixl_wrapper=Agent(w.nixl_wrapper,w)
  torch.nn.modules.module.register_module_forward_hook(capture)
  x=next(iter(kv_caches.values()))
  log('register',engine=self.engine_id,shape=list(x.shape),stride=x.stride(),dtype=x.dtype,layers=len(kv_caches),block_lengths=w.block_len_per_layer,device=os.environ['CUDA_VISIBLE_DEVICES'])
  (root/(role+'.engine')).write_text(self.engine_id)
  if role=='D':
   save(root/'D.identity',identity())
   original=w._read_blocks_for_req
   def checked(req_id,meta):
    if meta.local_block_ids:
     assert json.loads(path(req_id,'pin').read_text())==identity()
     grant=json.loads(path(req_id,'grant').read_text())
     assert grant['engine']==meta.remote_engine_id and grant['kv']['remote_block_ids']==meta.remote_block_ids
     if path(req_id,'stall').exists():
      log('stall',req_id)
      time.sleep(13)
    return original(req_id,meta)
   w._read_blocks_for_req=checked
  else:
   with guard():
    for file in root.glob('*.grant'):
     if json.loads(file.read_text())['engine']!=self.engine_id:
      log('old_epoch',file.name)
      file.unlink()
 def request_finished(self,request,block_ids):
  delay,p=super().request_finished(request,block_ids)
  k=request.request_id
  log('finish',k,delay=delay,status=request.status.name,prompt=request.num_prompt_tokens,blocks=block_ids)
  if delay:
   save(path(k,'grant'),dict(engine=self.engine_id,kv=p,until=self.connector_scheduler._reqs_need_send[k]))
  return delay,p
 def build_connector_meta(self,scheduler_output):
  m=super().build_connector_meta(scheduler_output)
  if role=='P':
   m.reqs_to_save=getattr(self,'pending_host',{})
   self.pending_host={}
  for k,v in m.reqs_to_recv.items():
   log('receive',k,local=v.local_block_ids,remote=v.remote_block_ids,engine=v.remote_engine_id)
  for k,n in scheduler_output.num_scheduled_tokens.items():
   log('scheduled',k,n=n)
   if role=='D' and n and not path(k,'first').exists():save(path(k,'first'),n)
  return m
 def get_finished(self,finished_req_ids):
  w=self.connector_worker
  if role!='P':return super().get_finished(finished_req_ids)
  with guard():
   for k,t in list(w._reqs_to_send.items()):
    if t<time.monotonic()+1 and alive(path(k,'pin')):
     w._reqs_to_send[k]=time.monotonic()+12
     log('renew',k)
   w._reqs_to_send=dict(sorted(w._reqs_to_send.items(),key=lambda x:x[1]))
   s,r=super().get_finished(finished_req_ids)
   for k in s:
    path(k,'grant').unlink(missing_ok=True)
    log('release',k,pinned=path(k,'pin').exists())
   return s,r
 def get_num_new_matched_tokens(self,request,num_computed_tokens):
  count,async_load=super().get_num_new_matched_tokens(request,num_computed_tokens)
  if async_load and request.kv_transfer_params.get('carry_first'):
   # D input contains the P-generated first token at position L.
   k=request.request_id
   L=len(request.prompt_token_ids)-1
   assert count>=1 and num_computed_tokens%16==0
   remote=count-1
   assert remote+num_computed_tokens==L
   log('positions',k,remote=remote,local=num_computed_tokens,next_position=L,first=request.prompt_token_ids[-1])
   save(path(k,'plan'),dict(local=num_computed_tokens,remote=remote))
   # Zero remote uses v0.11's empty local_block_ids notification path.
   return remote,remote>0
  return count,async_load
