import json,os,torch,functools,time
from pathlib import Path
from vllm import LLM,SamplingParams
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
import critical_worker as w
if __name__=='__main__':
    llm=LLM(model=os.environ['OLMOE'],dtype='bfloat16',max_model_len=4096,max_num_batched_tokens=4096,
        max_num_seqs=8,enable_prefix_caching=False,enforce_eager=True,gpu_memory_utilization=.70,generation_config='vllm',
        seed=5090,tensor_parallel_size=2,enable_expert_parallel=True,disable_custom_all_reduce=True,distributed_executor_backend='mp')
    try:
        llm.apply_model(w.init)
        def switch(mode,kind,force=None):
            llm.apply_model(functools.partial(w.switch,mode=mode,kind=kind,forced=force))
        def gen(p):
            o=llm.generate([dict(prompt_token_ids=p)],SamplingParams(temperature=0,ignore_eos=True,max_tokens=8),use_tqdm=False)[0]
            return list(o.outputs[0].token_ids)
        prompts=json.load(open('inputs.json'))
        cases=[prompts[0][:5],prompts[1][:17],prompts[2][:65],prompts[3]]
        traj=[]
        for j,p in enumerate(cases):
            ids=None
            for mode in w.modes:
                switch(mode,'check',ids)
                res=gen(p)
                if ids is None:ids=res
                assert ids==res
            traj.append(dict(prompt=p,ids=ids))
        (w.D/'trajectory.json').write_text(json.dumps(traj))
        records=[]
        for j in range(-3,12):
            for mode in w.modes[j%5:]+w.modes[:j%5]:
                switch(mode,'time' if j>=0 else 'warm')
                for i in (1,3):
                    t=time.perf_counter_ns()
                    ids=gen(cases[i])
                    dur=(time.perf_counter_ns()-t)/1e6
                    records.append(dict(mode=mode,round=j,n=len(cases[i]),ids=ids,wall_ms=dur))
            print('round',j,flush=True)
        (w.D/'critical_requests.json').write_text(json.dumps(records))
        switch('native','idle')
        print(llm.apply_model(w.done))
    finally:
        llm.llm_engine.engine_core.shutdown()
        cleanup_dist_env_and_memory()
