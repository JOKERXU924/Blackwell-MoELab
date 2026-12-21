import torch,time
from nixl._api import nixl_agent
a,b=nixl_agent('p09src'),nixl_agent('p09dst')
x=torch.arange(65536,device='cuda:0',dtype=torch.int32)
y=torch.zeros_like(x,device='cuda:1')
for i in [0,1]:torch.cuda.synchronize(i)
rx,ry=a.register_memory([x]),b.register_memory([y])
name=a.add_remote_agent(b.get_agent_metadata())
h=a.initialize_xfer('WRITE',a.get_xfer_descs([x]),b.get_xfer_descs([y]),name)
s=a.transfer(h)
deadline=time.time()+10
while s=='PROC' and time.time()<deadline:s=a.check_xfer_state(h)
assert s=='DONE' and torch.equal(x.cpu(),y.cpu()),s
print('PASS',a.query_xfer_backend(h),x.nbytes,'cuda:0 -> cuda:1',flush=True)
a.release_xfer_handle(h)
a.deregister_memory(rx)
b.deregister_memory(ry)
