from nixl._api import nixl_agent,nixl_agent_config
import sys,time,numpy as np
a,b=[nixl_agent(k,nixl_agent_config(num_threads=int(sys.argv[1]))) for k in ['source29','dest29']]
x=np.arange(32*4*1024**2,dtype='uint8')
y=np.zeros_like(x)
def reg(agent,x):
 p=x.ctypes.data
 agent.register_memory([(p,len(x),0,'')],'DRAM')
 return [(p+i*65536,65536,0) for i in range(2048)]
rx=reg(a,x);ry=reg(b,y)
name=b.add_remote_agent(a.get_agent_metadata())
l=b.prep_xfer_dlist('',ry,'DRAM')
r=b.prep_xfer_dlist(name,rx,'DRAM')
ids=[64*i+j for i in range(32) for j in range(32)]
for j in range(5):
 h=b.make_prepped_xfer('READ',l,ids,r,ids,notif_msg=b'29')
 t=time.monotonic()
 b.transfer(h)
 while b.check_xfer_state(h)!='DONE':
  assert time.monotonic()-t<5
  time.sleep(.0002)
 print(round(1e3*(time.monotonic()-t),1),flush=True)
 assert np.array_equal(x.reshape(32,-1)[:,:2097152],y.reshape(32,-1)[:,:2097152])
 b.release_xfer_handle(h)
 a.get_new_notifs()
