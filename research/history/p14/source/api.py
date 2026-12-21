from pathlib import Path
import importlib.util,ast,hashlib
from importlib.metadata import version
assert version('vllm')=='0.11.0'
root=Path(importlib.util.find_spec('vllm').origin).parent
items={'engine/arg_utils.py':['_set_default_args','create_engine_config'],
'v1/engine/core.py':['step','step_with_batch_queue'],
'v1/core/sched/scheduler.py':['schedule','update_from_output','finish_requests','_free_request','_update_waiting_for_remote_kv'],
'v1/core/sched/async_scheduler.py':['_update_after_schedule','_update_request_with_output'],
'v1/core/kv_cache_manager.py':['allocate_slots','get_computed_blocks','free','cache_blocks'],
'v1/core/block_pool.py':['get_new_blocks','touch','free_blocks'],
'distributed/kv_transfer/kv_connector/v1/nixl_connector.py':['get_num_new_matched_tokens','update_state_after_alloc','request_finished','_read_blocks','_get_new_notifs','get_finished'],
'v1/worker/gpu_model_runner.py':['execute_model','_sample']}
print('# vLLM 0.11.0 锁定接口与源码哈希')
for file,names in items.items():
    path=root/file
    print('\n## vllm/'+file+'\n\nSHA256 `'+hashlib.sha256(path.read_bytes()).hexdigest()+'`\n')
    for c in ast.parse(path.read_text()).body:
        if isinstance(c,ast.ClassDef):
            for m in c.body:
                if isinstance(m,ast.FunctionDef) and m.name in names:
                    print('- L%d `%s.%s(%s)`'%(m.lineno,c.name,m.name,ast.unparse(m.args)))
