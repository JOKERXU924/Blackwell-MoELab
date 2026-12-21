from engine import *
llm,r=start(64)
try:
    print(generate(llm,[17,15,16],4))
    print('calls',r.model.grouped_calls)
    print('KV',[(x.shape,x.dtype) for x in r.kv_caches][:2])
finally:close(llm)
