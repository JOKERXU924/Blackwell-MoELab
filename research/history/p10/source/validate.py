import json
from pathlib import Path
def read(mode): return json.loads(Path('raw',mode+'.json').read_text())
ref=read('off')['requests']
for mode in ('count','off','native'):
    d=read(mode)
    enabled=mode=='count'
    assert d['requests']==ref and len(ref)==2
    assert len(d['states'])==3
    pids=set()
    for rank in range(2):
        states=[r[rank] for r in d['states']]
        a=states[0]
        pids.add(a['pid'])
        for x in states:
            assert x['rank']==x['device']==rank and x['world']==2 and x['pid']==a['pid']
            assert x['expert']=='FusedMoE' and x['local']==32
            assert bool(x['plugin'])==(mode!='off')
            assert x['same_entry'] and x['registered']==enabled
            assert x['original_count']==x['registrations']==int(enabled)
            assert x['model']==('MoelabOlmoeForCausalLM' if enabled else 'OlmoeForCausalLM')
            assert x['module']==('moelab_probe.model' if enabled else 'vllm.model_executor.models.olmoe')
            if enabled: assert x['attempts']>=3
            else: assert x['calls'] is x['rows'] is None
        if enabled:
            for start,end,req in zip(states,states[1:],ref):
                assert end['calls']-start['calls']==len(req['output'])
                assert end['rows']-start['rows']==len(req['prompt'])+len(req['output'])-1
        print(mode,rank,a['pid'],a['model'],a['registrations'],[x['calls'] for x in states],[x['rows'] for x in states])
    assert len(pids)==2
print('PASS')
